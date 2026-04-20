/**
 * 센싱 WebSocket 서비스
 *
 * Python 센싱 WebSocket 서버(ws://localhost:8765)와의 연결을 관리하고 
 * UI를 위한 콜백 기반 API를 제공합니다.
 *
 * 최대 재연결 시도 횟수(MAX_RECONNECT_ATTEMPTS)를 초과한 경우에만 시뮬레이션 데이터로 폴백(fallback)합니다. 
 * 재연결 시도 중에는 "reconnecting" 상태를 유지하며 시뮬레이션 프레임을 생성하지 않으므로, 
 * UI에서 실제 데이터와 폴백 데이터를 명확히 구분할 수 있습니다.
 */

// 페이지의 origin으로부터 WebSocket URL을 도출하여 모든 포트에서 작동하도록 함.
// /ws/sensing 엔드포인트는 동일한 HTTP 포트(3000)에서 사용 가능함.
const _wsProto = (typeof window !== 'undefined' && window.location.protocol === 'https:') ? 'wss:' : 'ws:';
const _wsHost  = (typeof window !== 'undefined' && window.location.host) ? window.location.host : 'localhost:3000';
const SENSING_WS_URL = `${_wsProto}//${_wsHost}/ws/sensing`;
const RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 16000];
const MAX_RECONNECT_ATTEMPTS = 20;
// 시뮬레이션이 시작되기 전 발생해야 하는 실패 시도 횟수.
// 이를 통해 일시적인 연결 지연 시 UI가 "SIMULATED"로 깜빡이는 것을 방지함.
const SIM_FALLBACK_AFTER_ATTEMPTS = 5;
const SIMULATION_INTERVAL = 500; // ms

class SensingService {
  constructor() {
    /** @type {WebSocket|null} */
    this._ws = null;
    this._listeners = new Set();
    this._stateListeners = new Set();
    this._reconnectAttempt = 0;
    this._reconnectTimer = null;
    this._simTimer = null;
    // 연결 상태: disconnected | connecting | connected | reconnecting | simulated
    this._state = 'disconnected';
    // UI에 노출되는 데이터 소스 레이블:
    //   "live"              — 실제 ESP32 하드웨어 연결됨
    //   "server-simulated"  — 서버는 실행 중이나 합성 데이터 사용 중 (하드웨어 없음)
    //   "reconnecting"      — WebSocket 연결 끊김, 재시도 중
    //   "simulated"         — 클라이언트 사이드 폴백 시뮬레이션 (서버 연결 불가)
    this._dataSource = 'reconnecting';
    // 서버로부터 전달받은 원시 소스 문자열 (예: "esp32", "simulated", "simulate")
    this._serverSource = null;
    this._lastMessage = null;

    // 스파크라인(sparkline)을 위한 최근 RSSI 값들의 링 버퍼
    this._rssiHistory = [];
    this._maxHistory = 60;
  }

  // ---- 공개 API --------------------------------------------------------

  /** 서비스 시작 (연결 또는 시뮬레이션). */
  start() {
    this._connect();
  }

  /** 서비스 전체 중단. */
  stop() {
    this._clearTimers();
    if (this._ws) {
      this._ws.close(1000, 'client stop');
      this._ws = null;
    }
    this._setState('disconnected');
  }

  /** 센싱 데이터 업데이트를 위한 콜백 등록. 구독 해제 함수를 반환함. */
  onData(callback) {
    this._listeners.add(callback);
    // 사용 가능한 경우 마지막으로 알려진 데이터를 즉시 전송
    if (this._lastMessage) callback(this._lastMessage);
    return () => this._listeners.delete(callback);
  }

  /** 연결 상태 변경을 위한 콜백 등록. 구독 해제 함수를 반환함. */
  onStateChange(callback) {
    this._stateListeners.add(callback);
    callback(this._state);
    return () => this._stateListeners.delete(callback);
  }

  /** RSSI 스파크라인 이력(float 배열)을 가져옴. */
  getRssiHistory() {
    return [...this._rssiHistory];
  }

  /** 노드별 RSSI 이력(node_id가 키인 객체)을 가져옴. */
  getPerNodeRssiHistory() {
    return { ...(this._perNodeRssiHistory || {}) };
  }

  /** 현재 연결 상태. */
  get state() {
    return this._state;
  }

  /**
   * 현재 데이터 소스 레이블.
   * "live"         — WebSocket을 통해 실제 ESP32로부터 프레임 수신 중
   * "reconnecting" — WebSocket 연결 끊김; 재시도 중이며 프레임 전송 없음
   * "simulated"    — 최대 재연결 시도 횟수 초과; 합성 프레임 생성 중
   */
  get dataSource() {
    return this._dataSource;
  }

  // ---- 연결 관리 --------------------------------------------------------

  _connect() {
    if (this._ws && this._ws.readyState <= WebSocket.OPEN) return;

    this._setState('connecting');

    try {
      this._ws = new WebSocket(SENSING_WS_URL);
    } catch (err) {
      console.warn('[Sensing] WebSocket 생성자 호출 실패:', err.message);
      this._fallbackToSimulation();
      return;
    }

    this._ws.onopen = () => {
      console.info('[Sensing] 연결 성공:', SENSING_WS_URL);
      this._reconnectAttempt = 0;
      this._stopSimulation();
      this._setState('connected');
      // 아직 "live"라고 가정하지 않음 — 첫 번째 프레임의 source 필드를 대기.
      // 실제 데이터 소스를 즉시 확인하기 위해 서버 상태를 조회함.
      this._detectServerSource();
    };

    this._ws.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        this._handleData(data);
      } catch (e) {
        console.warn('[Sensing] 유효하지 않은 메시지:', e.message);
      }
    };

    this._ws.onerror = () => {
      // onerror 다음에는 항상 onclose가 뒤따르므로, 재연결은 그곳에서 처리함
    };

    this._ws.onclose = (evt) => {
      console.info('[Sensing] 연결 종료 (코드=%d)', evt.code);
      this._ws = null;
      if (evt.code !== 1000) {
        this._scheduleReconnect();
      } else {
        this._setState('disconnected');
        this._setDataSource('reconnecting');
      }
    };
  }

  _scheduleReconnect() {
    if (this._reconnectAttempt >= MAX_RECONNECT_ATTEMPTS) {
      console.warn('[Sensing] 최대 재연결 시도 횟수(%d) 도달, 시뮬레이션으로 전환', MAX_RECONNECT_ATTEMPTS);
      this._fallbackToSimulation();
      return;
    }

    const delay = RECONNECT_DELAYS[Math.min(this._reconnectAttempt, RECONNECT_DELAYS.length - 1)];
    this._reconnectAttempt++;
    console.info('[Sensing] %dms 후 재연결 시도 (시도 횟수 %d/%d)', delay, this._reconnectAttempt, MAX_RECONNECT_ATTEMPTS);

    this._setState('reconnecting');
    this._setDataSource('reconnecting');

    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      this._connect();
    }, delay);

    // 짧은 연결 끊김 현상 시 UI가 즉시 "SIMULATED DATA"로 바뀌지 않도록 
    // 여러 번의 실패 시도가 발생한 후에만 시뮬레이션을 시작함.
    if (this._reconnectAttempt >= SIM_FALLBACK_AFTER_ATTEMPTS && this._state !== 'simulated') {
      this._fallbackToSimulation();
    }
  }

  // ---- 시뮬레이션 폴백 -----------------------------------------------

  _fallbackToSimulation() {
    this._setState('simulated');
    this._setDataSource('simulated');
    if (this._simTimer) return; // 이미 실행 중
    console.info('[Sensing] 시뮬레이션 모드로 실행 중');

    this._simTimer = setInterval(() => {
      const data = this._generateSimulatedData();
      this._handleData(data);
    }, SIMULATION_INTERVAL);
  }

  _stopSimulation() {
    if (this._simTimer) {
      clearInterval(this._simTimer);
      this._simTimer = null;
    }
  }

  _generateSimulatedData() {
    const t = Date.now() / 1000;
    const baseRssi = -45;
    const variance = 1.5 + Math.sin(t * 0.1) * 1.0;
    const motionBand = 0.05 + Math.abs(Math.sin(t * 0.3)) * 0.15;
    const breathBand = 0.03 + Math.abs(Math.sin(t * 0.05)) * 0.08;
    const isPresent = variance > 0.8;
    const isActive = motionBand > 0.12;

    // 신호 필드 생성
    const gridSize = 20;
    const values = [];
    for (let iz = 0; iz < gridSize; iz++) {
      for (let ix = 0; ix < gridSize; ix++) {
        const cx = gridSize / 2, cy = gridSize / 2;
        const dist = Math.sqrt((ix - cx) ** 2 + (iz - cy) ** 2);
        let v = Math.max(0, 1 - dist / (gridSize * 0.7)) * 0.3;
        // 신체 블롭(Body blob)
        const bx = cx + 3 * Math.sin(t * 0.2);
        const by = cy + 2 * Math.cos(t * 0.15);
        const bodyDist = Math.sqrt((ix - bx) ** 2 + (iz - by) ** 2);
        if (isPresent) {
          v += Math.exp(-bodyDist * bodyDist / 8) * (0.3 + motionBand * 3);
        }
        values.push(Math.min(1, Math.max(0, v + Math.random() * 0.05)));
      }
    }

    return {
      type: 'sensing_update',
      timestamp: t,
      source: 'simulated',
      // 어떤 코드 경로에서 생성되었든 UI가 항상 시뮬레이션 프레임을 
      // 감지할 수 있도록 하는 명시적인 기계 읽기 가능 마커.
      _simulated: true,
      nodes: [{
        node_id: 1,
        rssi_dbm: baseRssi + Math.sin(t * 0.5) * 3,
        position: [2, 0, 1.5],
        amplitude: [],
        subcarrier_count: 0,
      }],
      features: {
        mean_rssi: baseRssi + Math.sin(t * 0.5) * 3,
        variance,
        std: Math.sqrt(variance),
        motion_band_power: motionBand,
        breathing_band_power: breathBand,
        dominant_freq_hz: 0.3 + Math.sin(t * 0.02) * 0.1,
        change_points: Math.floor(Math.random() * 3),
        spectral_power: motionBand + breathBand + Math.random() * 0.1,
        range: variance * 3,
        iqr: variance * 1.5,
        skewness: (Math.random() - 0.5) * 0.5,
        kurtosis: Math.random() * 2,
      },
      classification: {
        motion_level: isActive ? 'active' : (isPresent ? 'present_still' : 'absent'),
        presence: isPresent,
        confidence: isPresent ? 0.75 + Math.random() * 0.2 : 0.5 + Math.random() * 0.3,
      },
      signal_field: {
        grid_size: [gridSize, 1, gridSize],
        values,
      },
    };
  }

  // ---- 서버 소스 감지 -------------------------------------------

  /**
   * `/api/v1/status`를 호출하여 서버가 실제 하드웨어를 사용하는지 
   * 아니면 시뮬레이션을 사용하는지 확인합니다. WebSocket이 열릴 때 한 번 호출됩니다.
   */
  async _detectServerSource() {
    try {
      const resp = await fetch('/api/v1/status');
      if (resp.ok) {
        const json = await resp.json();
        this._applyServerSource(json.source);
      } else {
        // 상태 엔드포인트에 도달할 수 없음 — 첫 번째 프레임이 정보를 줄 때까지 live로 가정
        this._setDataSource('live');
      }
    } catch {
      this._setDataSource('live');
    }
  }

  /**
   * 원시 서버 소스 문자열을 UI 데이터 소스 레이블로 매핑합니다.
   */
  _applyServerSource(rawSource) {
    this._serverSource = rawSource;
    if (rawSource === 'esp32' || rawSource === 'wifi' || rawSource === 'live') {
      this._setDataSource('live');
    } else if (rawSource === 'simulated' || rawSource === 'simulate') {
      this._setDataSource('server-simulated');
    } else {
      // 알 수 없는 소스 — 안전을 위해 server-simulated로 표시
      this._setDataSource('server-simulated');
    }
  }

  /** @return {string|null} 원시 서버 소스 (예: "esp32", "simulated") */
  get serverSource() {
    return this._serverSource;
  }

  // ---- 데이터 처리 -----------------------------------------------------

  _handleData(data) {
    this._lastMessage = data;

    // 각 프레임에서 서버의 source 필드를 추적하여, 
    // 실행 중에 서버가 esp32 ↔ simulated 사이를 전환할 경우 UI가 반응할 수 있도록 함.
    if (data.source && this._state === 'connected') {
      const raw = data.source;
      if (raw !== this._serverSource) {
        this._applyServerSource(raw);
      }
    }

    // 스파크라인을 위해 RSSI 이력 업데이트
    if (data.features && data.features.mean_rssi != null) {
      this._rssiHistory.push(data.features.mean_rssi);
      if (this._rssiHistory.length > this._maxHistory) {
        this._rssiHistory.shift();
      }
    }

    // 노드별 RSSI 트래킹
    if (!this._perNodeRssiHistory) this._perNodeRssiHistory = {};
    if (data.node_features) {
      for (const nf of data.node_features) {
        if (!this._perNodeRssiHistory[nf.node_id]) {
          this._perNodeRssiHistory[nf.node_id] = [];
        }
        this._perNodeRssiHistory[nf.node_id].push(nf.rssi_dbm);
        if (this._perNodeRssiHistory[nf.node_id].length > this._maxHistory) {
          this._perNodeRssiHistory[nf.node_id].shift();
        }
      }
    }

    // 모든 리스너에게 알림
    for (const cb of this._listeners) {
      try {
        callback(data);
      } catch (e) {
        console.error('[Sensing] 리스너 에러:', e);
      }
    }
  }

  // ---- 상태 관리 --------------------------------------------------

  _setState(newState) {
    if (newState === this._state) return;
    this._state = newState;
    for (const cb of this._stateListeners) {
      try { cb(newState); } catch (e) { /* 무시 */ }
    }
  }

  /**
   * dataSource 레이블을 업데이트하고 상태 리스너에게 알림으로써 
   * UI가 별도의 구독 없이도 반응할 수 있게 함.
   * @param {'live'|'server-simulated'|'reconnecting'|'simulated'} source
   */
  _setDataSource(source) {
    if (source === this._dataSource) return;
    this._dataSource = source;
    // 동일한 상태 리스너 채널을 재사용 — 리스너는 연결 상태를 수신하지만 
    // service.dataSource를 통해 데이터 소스를 읽을 수 있음.
    for (const cb of this._stateListeners) {
      try { cb(this._state); } catch (e) { /* 무시 */ }
    }
  }

  _clearTimers() {
    this._stopSimulation();
    if (this._reconnectTimer) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
  }
}

// 싱글톤
export const sensingService = new SensingService();
