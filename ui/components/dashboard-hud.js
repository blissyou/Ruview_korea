// 대시보드 HUD 오버레이 - WiFi DensePose 3D 시각화
// 연결 상태, FPS 카운터, 감지 신뢰도, 인원수, 센싱 모드 등을 표시합니다.

export class DashboardHUD {
  constructor(container) {
    this.container = typeof container === 'string'
      ? document.getElementById(container)
      : container;

    // 상태 정보
    this.state = {
      connectionStatus: 'disconnected', // connected, disconnected, connecting, error
      isRealData: false,
      fps: 0,
      confidence: 0,
      personCount: 0,
      sensingMode: 'Mock',    // CSI, RSSI, Mock
      latency: 0,
      messageCount: 0,
      uptime: 0
    };

    this._fpsFrames = [];
    this._lastFpsUpdate = 0;

    this._build();
  }

  _build() {
    // HUD 오버레이 컨테이너 생성
    this.hudElement = document.createElement('div');
    this.hudElement.id = 'viz-hud';
    this.hudElement.innerHTML = `
      <style>
        #viz-hud {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          pointer-events: none;
          z-index: 100;
          font-family: 'Courier New', 'Consolas', monospace;
          color: #88ccff;
        }
        #viz-hud * {
          pointer-events: none;
        }

        /* 데이터 소스 배너 */
        .hud-banner {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          text-align: center;
          padding: 6px 0;
          font-size: 14px;
          font-weight: bold;
          letter-spacing: 3px;
          text-transform: uppercase;
          z-index: 110;
        }
        .hud-banner.mock {
          background: linear-gradient(90deg, rgba(180,100,0,0.85) 0%, rgba(200,120,0,0.85) 50%, rgba(180,100,0,0.85) 100%);
          color: #fff;
          border-bottom: 2px solid #ff8800;
        }
        .hud-banner.real {
          background: linear-gradient(90deg, rgba(0,120,60,0.85) 0%, rgba(0,160,80,0.85) 50%, rgba(0,120,60,0.85) 100%);
          color: #fff;
          border-bottom: 2px solid #00ff66;
          animation: pulse-green 2s ease-in-out infinite;
        }
        @keyframes pulse-green {
          0%, 100% { border-bottom-color: #00ff66; }
          50% { border-bottom-color: #00cc44; }
        }

        /* 왼쪽 상단: 연결 정보 */
        .hud-top-left {
          position: absolute;
          top: 40px;
          left: 12px;
          display: flex;
          flex-direction: column;
          gap: 4px;
        }
        .hud-row {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 11px;
          line-height: 1.4;
        }
        .hud-label {
          color: #5588aa;
          min-width: 65px;
          text-transform: uppercase;
          font-size: 9px;
          letter-spacing: 1px;
        }
        .hud-value {
          color: #aaddff;
          font-weight: bold;
          font-size: 12px;
        }

        /* 상태 점(Dot) */
        .hud-status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          display: inline-block;
          margin-right: 4px;
        }
        .hud-status-dot.connected {
          background: #00ff66;
          box-shadow: 0 0 6px #00ff66;
        }
        .hud-status-dot.disconnected {
          background: #666;
        }
        .hud-status-dot.connecting {
          background: #ffaa00;
          box-shadow: 0 0 6px #ffaa00;
          animation: blink 1s infinite;
        }
        .hud-status-dot.error {
          background: #ff3344;
          box-shadow: 0 0 6px #ff3344;
        }
        @keyframes blink {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.3; }
        }

        /* 오른쪽 상단: 성능 정보 */
        .hud-top-right {
          position: absolute;
          top: 40px;
          right: 12px;
          display: flex;
          flex-direction: column;
          align-items: flex-end;
          gap: 4px;
        }
        .hud-fps {
          font-size: 22px;
          font-weight: bold;
          color: #00ff88;
          line-height: 1;
        }
        .hud-fps.low { color: #ff4444; }
        .hud-fps.mid { color: #ffaa00; }
        .hud-fps.high { color: #00ff88; }

        /* 왼쪽 하단: 감지 정보 */
        .hud-bottom-left {
          position: absolute;
          bottom: 12px;
          left: 12px;
          display: flex;
          flex-direction: column;
          gap: 4px;
        }
        .hud-person-count {
          font-size: 28px;
          font-weight: bold;
          line-height: 1;
        }
        .hud-confidence-bar {
          width: 120px;
          height: 6px;
          background: rgba(20, 30, 50, 0.8);
          border: 1px solid #223344;
          border-radius: 3px;
          overflow: hidden;
        }
        .hud-confidence-fill {
          height: 100%;
          border-radius: 3px;
          transition: width 0.3s ease, background 0.3s ease;
        }

        /* 오른쪽 하단: 센싱 모드 */
        .hud-bottom-right {
          position: absolute;
          bottom: 12px;
          right: 12px;
          display: flex;
          flex-direction: column;
          align-items: flex-end;
          gap: 4px;
        }
        .hud-mode-badge {
          padding: 3px 10px;
          border-radius: 4px;
          font-size: 11px;
          font-weight: bold;
          letter-spacing: 1px;
          text-transform: uppercase;
        }
        .hud-mode-badge.csi {
          background: rgba(0, 100, 200, 0.7);
          border: 1px solid #0088ff;
          color: #aaddff;
        }
        .hud-mode-badge.rssi {
          background: rgba(100, 0, 200, 0.7);
          border: 1px solid #8800ff;
          color: #ddaaff;
        }
        .hud-mode-badge.mock {
          background: rgba(120, 80, 0, 0.7);
          border: 1px solid #ff8800;
          color: #ffddaa;
        }

        /* 모서리 브래킷 장식 */
        .hud-corner {
          position: absolute;
          width: 20px;
          height: 20px;
          border-color: rgba(100, 150, 200, 0.3);
          border-style: solid;
        }
        .hud-corner.tl { top: 36px; left: 4px; border-width: 1px 0 0 1px; }
        .hud-corner.tr { top: 36px; right: 4px; border-width: 1px 1px 0 0; }
        .hud-corner.bl { bottom: 4px; left: 4px; border-width: 0 0 1px 1px; }
        .hud-corner.br { bottom: 4px; right: 4px; border-width: 0 1px 1px 0; }

        /* 조작 힌트 */
        .hud-controls-hint {
          position: absolute;
          bottom: 50px;
          left: 50%;
          transform: translateX(-50%);
          font-size: 10px;
          color: #445566;
          text-align: center;
          opacity: 0.6;
        }
      </style>

      <!-- 데이터 소스 배너 -->
      <div class="hud-banner mock" id="hud-banner">목(MOCK) 데이터</div>

      <!-- 모서리 장식 -->
      <div class="hud-corner tl"></div>
      <div class="hud-corner tr"></div>
      <div class="hud-corner bl"></div>
      <div class="hud-corner br"></div>

      <!-- 왼쪽 상단: 연결 정보 -->
      <div class="hud-top-left">
        <div class="hud-row">
          <span class="hud-status-dot disconnected" id="hud-status-dot"></span>
          <span class="hud-value" id="hud-conn-status">연결 끊김</span>
        </div>
        <div class="hud-row">
          <span class="hud-label">지연 시간</span>
          <span class="hud-value" id="hud-latency">-- ms</span>
        </div>
        <div class="hud-row">
          <span class="hud-label">메시지 수</span>
          <span class="hud-value" id="hud-msg-count">0</span>
        </div>
        <div class="hud-row">
          <span class="hud-label">가동 시간</span>
          <span class="hud-value" id="hud-uptime">0s</span>
        </div>
      </div>

      <!-- 오른쪽 상단: FPS -->
      <div class="hud-top-right">
        <div class="hud-fps high" id="hud-fps">-- FPS</div>
        <div class="hud-row">
          <span class="hud-label">프레임 시간</span>
          <span class="hud-value" id="hud-frame-time">-- ms</span>
        </div>
      </div>

      <!-- 왼쪽 하단: 감지 정보 -->
      <div class="hud-bottom-left">
        <div class="hud-row">
          <span class="hud-label">인원수</span>
          <span class="hud-person-count hud-value" id="hud-person-count">0</span>
        </div>
        <div class="hud-row">
          <span class="hud-label">신뢰도</span>
          <span class="hud-value" id="hud-confidence">0%</span>
        </div>
        <div class="hud-confidence-bar">
          <div class="hud-confidence-fill" id="hud-confidence-fill" style="width: 0%; background: #334455;"></div>
        </div>
      </div>

      <!-- 오른쪽 하단: 센싱 모드 -->
      <div class="hud-bottom-right">
        <div class="hud-mode-badge mock" id="hud-mode-badge">MOCK</div>
        <div class="hud-row" style="margin-top: 4px;">
          <span class="hud-label">WiFi DensePose</span>
        </div>
      </div>

      <!-- 조작 힌트 -->
      <div class="hud-controls-hint">
        드래그: 회전 | 스크롤: 줌 | 우클릭: 이동
      </div>
    `;

    this.container.style.position = 'relative';
    this.container.appendChild(this.hudElement);

    // DOM 참조 캐싱
    this._els = {
      banner: this.hudElement.querySelector('#hud-banner'),
      statusDot: this.hudElement.querySelector('#hud-status-dot'),
      connStatus: this.hudElement.querySelector('#hud-conn-status'),
      latency: this.hudElement.querySelector('#hud-latency'),
      msgCount: this.hudElement.querySelector('#hud-msg-count'),
      uptime: this.hudElement.querySelector('#hud-uptime'),
      fps: this.hudElement.querySelector('#hud-fps'),
      frameTime: this.hudElement.querySelector('#hud-frame-time'),
      personCount: this.hudElement.querySelector('#hud-person-count'),
      confidence: this.hudElement.querySelector('#hud-confidence'),
      confidenceFill: this.hudElement.querySelector('#hud-confidence-fill'),
      modeBadge: this.hudElement.querySelector('#hud-mode-badge')
    };
  }

  // 외부 데이터로부터 상태 업데이트
  updateState(newState) {
    Object.assign(this.state, newState);
    this._render();
  }

  // FPS 추적 - 매 프레임마다 호출
  tickFPS() {
    const now = performance.now();
    this._fpsFrames.push(now);

    // 최근 1초 동안의 프레임만 유지
    while (this._fpsFrames.length > 0 && this._fpsFrames[0] < now - 1000) {
      this._fpsFrames.shift();
    }

    // 초당 최대 4회 FPS 디스플레이 업데이트
    if (now - this._lastFpsUpdate > 250) {
      this.state.fps = this._fpsFrames.length;
      const frameTime = this._fpsFrames.length > 1
        ? (now - this._fpsFrames[0]) / (this._fpsFrames.length - 1)
        : 0;
      this._lastFpsUpdate = now;

      // FPS 요소 업데이트
      this._els.fps.textContent = `${this.state.fps} FPS`;
      this._els.fps.className = 'hud-fps ' + (
        this.state.fps >= 50 ? 'high' : this.state.fps >= 25 ? 'mid' : 'low'
      );
      this._els.frameTime.textContent = `${frameTime.toFixed(1)} ms`;
    }
  }

  _render() {
    const { state } = this;

    // 배너 업데이트
    if (state.isRealData) {
      this._els.banner.textContent = '실제 데이터 - 라이브 스트림';
      this._els.banner.className = 'hud-banner real';
    } else {
      this._els.banner.textContent = '목(MOCK) 데이터 - 데모 모드';
      this._els.banner.className = 'hud-banner mock';
    }

    // 연결 상태 업데이트
    this._els.statusDot.className = `hud-status-dot ${state.connectionStatus}`;
    const statusText = {
      connected: '연결됨',
      disconnected: '연결 끊김',
      connecting: '연결 중...',
      error: '에러'
    };
    this._els.connStatus.textContent = statusText[state.connectionStatus] || '알 수 없음';

    // 지연 시간 업데이트
    this._els.latency.textContent = state.latency > 0 ? `${state.latency.toFixed(0)} ms` : '-- ms';

    // 메시지 수 업데이트
    this._els.msgCount.textContent = state.messageCount.toLocaleString();

    // 가동 시간 업데이트
    const uptimeSec = Math.floor(state.uptime);
    if (uptimeSec < 60) {
      this._els.uptime.textContent = `${uptimeSec}s`;
    } else if (uptimeSec < 3600) {
      this._els.uptime.textContent = `${Math.floor(uptimeSec / 60)}m ${uptimeSec % 60}s`;
    } else {
      const h = Math.floor(uptimeSec / 3600);
      const m = Math.floor((uptimeSec % 3600) / 60);
      this._els.uptime.textContent = `${h}h ${m}m`;
    }

    // 인원수 업데이트
    this._els.personCount.textContent = state.personCount;
    this._els.personCount.style.color = state.personCount > 0 ? '#00ff88' : '#556677';

    // 신뢰도 업데이트
    const confPct = (state.confidence * 100).toFixed(1);
    this._els.confidence.textContent = `${confPct}%`;
    this._els.confidenceFill.style.width = `${state.confidence * 100}%`;
    // 색 온도: 빨강 (낮음) -> 노랑 (중간) -> 초록 (높음)
    const confHue = state.confidence * 120; // 0=빨강, 60=노랑, 120=초록
    this._els.confidenceFill.style.background = `hsl(${confHue}, 100%, 45%)`;

    // 센싱 모드 업데이트
    const modeLower = (state.sensingMode || 'Mock').toLowerCase();
    this._els.modeBadge.textContent = state.sensingMode.toUpperCase();
    this._els.modeBadge.className = `hud-mode-badge ${modeLower}`;
  }

  dispose() {
    if (this.hudElement && this.hudElement.parentNode) {
      this.hudElement.parentNode.removeChild(this.hudElement);
    }
  }
}
