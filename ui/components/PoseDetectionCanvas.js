// WiFi-DensePose UI를 위한 PoseDetectionCanvas 컴포넌트

import { PoseRenderer } from '../utils/pose-renderer.js';
import { poseService } from '../services/pose.service.js';
import { SettingsPanel } from './SettingsPanel.js';

export class PoseDetectionCanvas {
  constructor(containerId, options = {}) {
    this.containerId = containerId;
    this.container = document.getElementById(containerId);
    
    if (!this.container) {
      throw new Error(`ID가 '${containerId}'인 컨테이너를 찾을 수 없습니다`);
    }

    this.config = {
      width: 800,
      height: 600,
      autoResize: true,
      enableStats: true,
      enableControls: true,
      zoneId: 'zone_1',
      updateInterval: 50, // ms
      ...options
    };

    this.state = {
      isActive: false,
      connectionState: 'disconnected',
      lastPoseData: null,
      errorMessage: null,
      frameCount: 0,
      startTime: Date.now()
    };

    this.callbacks = {
      onStateChange: null,
      onPoseUpdate: null,
      onError: null,
      onConnectionChange: null
    };

    this.logger = this.createLogger();
    this.unsubscribeFunctions = [];
    
    // 설정 패널 초기화
    this.settingsPanel = null;

    // 포즈 잔상(trail) 상태
    this.poseTrail = [];
    this.showTrail = false;
    this.maxTrailLength = 10;

    // 컴포넌트 초기화
    this.initializeComponent();
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[CANVAS-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[CANVAS-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[CANVAS-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[CANVAS-ERROR]', new Date().toISOString(), ...args)
    };
  }

  initializeComponent() {
    this.logger.info('PoseDetectionCanvas 컴포넌트 초기화 중', { containerId: this.containerId });
    
    // DOM 구조 생성
    this.createDOMStructure();
    
    // 캔버스 및 렌더러 초기화
    this.initializeCanvas();
    
    // 이벤트 핸들러 설정
    this.setupEventHandlers();
    
    // 포즈 서비스 구독 설정
    this.setupPoseServiceSubscription();

    this.logger.info('PoseDetectionCanvas 컴포넌트가 성공적으로 초기화되었습니다');
  }

  createDOMStructure() {
    this.container.innerHTML = `
      <div class="pose-detection-canvas-wrapper">
        <div class="pose-canvas-header">
          <div class="pose-canvas-title">
            <h3>인체 포즈 감지</h3>
            <div class="connection-status">
              <span class="status-indicator" id="status-indicator-${this.containerId}"></span>
              <span class="status-text" id="status-text-${this.containerId}">연결 끊김</span>
            </div>
          </div>
          <div class="pose-canvas-controls" id="controls-${this.containerId}" ${!this.config.enableControls ? 'style="display:none"' : ''}>
            <button class="btn btn-start" id="start-btn-${this.containerId}">&#9654; 시작</button>
            <button class="btn btn-stop" id="stop-btn-${this.containerId}" disabled>&#9632; 중단</button>
            <button class="btn btn-reconnect" id="reconnect-btn-${this.containerId}" disabled>&#8635; 재연결</button>
            <button class="btn btn-demo" id="demo-btn-${this.containerId}">&#9881; 데모</button>
            <select class="mode-select" id="mode-select-${this.containerId}">
              <option value="skeleton">스켈레톤</option>
              <option value="keypoints">키포인트</option>
              <option value="heatmap">히트맵</option>
              <option value="dense">덴스(Dense)</option>
            </select>
            <button class="btn btn-trail" id="trail-btn-${this.containerId}">&#9676; 잔상</button>
            <button class="btn btn-settings" id="settings-btn-${this.containerId}">&#9881; 설정</button>
          </div>
        </div>
        <div class="pose-canvas-container">
          <canvas id="pose-canvas-${this.containerId}" class="pose-canvas"></canvas>
          <div class="pose-canvas-overlay" id="overlay-${this.containerId}">
            <div class="pose-stats" id="stats-${this.containerId}"></div>
            <div class="pose-error" id="error-${this.containerId}" style="display: none;"></div>
          </div>
        </div>
      </div>
    `;

    // CSS 스타일 추가
    this.addComponentStyles();
  }

  addComponentStyles() {
    const style = document.createElement('style');
    style.textContent = `
      .pose-detection-canvas-wrapper {
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px;
        overflow: hidden;
        background: #0d1117;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      }

      .pose-canvas-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px 16px;
        background: rgba(15, 20, 35, 0.95);
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
      }

      .pose-canvas-title {
        display: flex;
        align-items: center;
        gap: 15px;
      }

      .pose-canvas-title h3 {
        margin: 0;
        color: #e0e0e0;
        font-size: 16px;
        font-weight: 600;
      }

      .connection-status {
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        background: rgba(30, 40, 60, 0.6);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
      }

      .status-indicator {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #4a5568;
        transition: background-color 0.3s;
      }

      .status-indicator.connected { background: #00cc88; box-shadow: 0 0 6px rgba(0, 204, 136, 0.5); }
      .status-indicator.connecting { background: #fbbf24; box-shadow: 0 0 6px rgba(251, 191, 36, 0.5); animation: pulse 1.5s ease-in-out infinite; }
      .status-indicator.error { background: #ef4444; box-shadow: 0 0 6px rgba(239, 68, 68, 0.5); }
      .status-indicator.disconnected { background: #4a5568; }

      .status-text {
        font-size: 11px;
        color: #8899aa;
        min-width: 70px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
      }

      .pose-canvas-controls {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: nowrap;
      }

      .btn {
        padding: 8px 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        background: rgba(30, 40, 60, 0.8);
        color: #c8d0dc;
        cursor: pointer;
        font-size: 13px;
        font-weight: 500;
        transition: all 0.2s ease;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
        text-decoration: none;
        display: inline-flex;
        align-items: center;
        gap: 4px;
        min-width: 80px;
        justify-content: center;
      }

      .btn:hover:not(:disabled) {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.3);
      }

      .btn:active:not(:disabled) {
        transform: translateY(0);
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
      }

      .btn:disabled {
        opacity: 0.35;
        cursor: not-allowed;
        background: rgba(20, 30, 50, 0.6);
        color: #4a5568;
        transform: none !important;
        box-shadow: none !important;
      }

      .btn-start {
        background: rgba(0, 204, 136, 0.15);
        color: #00cc88;
        border-color: rgba(0, 204, 136, 0.3);
      }

      .btn-start:hover:not(:disabled) {
        background: rgba(0, 204, 136, 0.25);
        border-color: rgba(0, 204, 136, 0.5);
        box-shadow: 0 4px 12px rgba(0, 204, 136, 0.2);
      }

      .btn-stop {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border-color: rgba(239, 68, 68, 0.3);
      }

      .btn-stop:hover:not(:disabled) {
        background: rgba(239, 68, 68, 0.25);
        border-color: rgba(239, 68, 68, 0.5);
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2);
      }

      .btn-reconnect {
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border-color: rgba(59, 130, 246, 0.3);
      }

      .btn-reconnect:hover:not(:disabled) {
        background: rgba(59, 130, 246, 0.25);
        border-color: rgba(59, 130, 246, 0.5);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.2);
      }

      .btn-demo {
        background: rgba(139, 92, 246, 0.15);
        color: #a78bfa;
        border-color: rgba(139, 92, 246, 0.3);
      }

      .btn-demo:hover:not(:disabled) {
        background: rgba(139, 92, 246, 0.25);
        border-color: rgba(139, 92, 246, 0.5);
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.2);
      }

      .btn-settings {
        background: rgba(100, 116, 139, 0.15);
        color: #94a3b8;
        border-color: rgba(100, 116, 139, 0.3);
      }

      .btn-settings:hover:not(:disabled) {
        background: rgba(100, 116, 139, 0.25);
        border-color: rgba(100, 116, 139, 0.5);
      }

      .btn-trail {
        background: rgba(0, 212, 255, 0.1);
        color: #5ec4d4;
        border-color: rgba(0, 212, 255, 0.25);
      }

      .btn-trail:hover:not(:disabled) {
        background: rgba(0, 212, 255, 0.2);
        border-color: rgba(0, 212, 255, 0.45);
        box-shadow: 0 4px 12px rgba(0, 212, 255, 0.15);
      }

      .btn-trail.active {
        background: rgba(0, 212, 255, 0.2);
        color: #00d4ff;
        border-color: rgba(0, 212, 255, 0.5);
        box-shadow: 0 0 8px rgba(0, 212, 255, 0.2);
      }

      .mode-select {
        padding: 8px 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        background: rgba(30, 40, 60, 0.8);
        color: #b0b8c8;
        font-size: 13px;
        cursor: pointer;
      }

      .mode-select:focus {
        outline: none;
        border-color: rgba(139, 92, 246, 0.5);
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.15);
      }

      .mode-select option {
        background: #1a2234;
        color: #c8d0dc;
      }

      .pose-canvas-container {
        position: relative;
        background: #000;
      }

      .pose-canvas {
        display: block;
        width: 100%;
        height: auto;
        background: #000;
      }

      .pose-canvas-overlay {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        pointer-events: none;
        z-index: 10;
      }

      .pose-stats {
        position: absolute;
        top: 10px;
        right: 10px;
        background: rgba(0, 0, 0, 0.7);
        color: white;
        padding: 8px;
        border-radius: 4px;
        font-size: 11px;
        line-height: 1.4;
        font-family: monospace;
        max-width: 200px;
      }

      .pose-error {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(220, 53, 69, 0.9);
        color: white;
        padding: 15px;
        border-radius: 4px;
        font-size: 14px;
        text-align: center;
        max-width: 80%;
      }
    `;
    
    if (!document.querySelector('#pose-canvas-styles')) {
      style.id = 'pose-canvas-styles';
      document.head.appendChild(style);
    }
  }

  initializeCanvas() {
    this.canvas = document.getElementById(`pose-canvas-${this.containerId}`);
    this.canvas.width = this.config.width;
    this.canvas.height = this.config.height;

    // 렌더러 초기화
    this.renderer = new PoseRenderer(this.canvas, {
      showDebugInfo: this.config.enableStats,
      mode: 'skeleton'
    });

    this.logger.debug('캔버스 및 렌더러 초기화 완료', { 
      width: this.config.width, 
      height: this.config.height 
    });

    // 자동 크기 조절 처리
    if (this.config.autoResize) {
      this.setupAutoResize();
    }
  }

  setupAutoResize() {
    const resizeObserver = new ResizeObserver(entries => {
      const entry = entries[0];
      const { width } = entry.contentRect;
      const height = Math.round(width * 0.75); // 4:3 종횡비
      
      this.renderer.resize(width, height);
      this.logger.debug('캔버스 크기 자동 조절됨', { width, height });
    });

    resizeObserver.observe(this.container);
    this.resizeObserver = resizeObserver;
  }

  setupEventHandlers() {
    // 시작 버튼
    const startBtn = document.getElementById(`start-btn-${this.containerId}`);
    startBtn.addEventListener('click', () => this.start());

    // 중단 버튼
    const stopBtn = document.getElementById(`stop-btn-${this.containerId}`);
    stopBtn.addEventListener('click', () => this.stop());

    // 재연결 버튼
    const reconnectBtn = document.getElementById(`reconnect-btn-${this.containerId}`);
    reconnectBtn.addEventListener('click', () => this.reconnect());

    // 데모 버튼
    const demoBtn = document.getElementById(`demo-btn-${this.containerId}`);
    demoBtn.addEventListener('click', () => this.toggleDemo());

    // 잔상 토글 버튼
    const trailBtn = document.getElementById(`trail-btn-${this.containerId}`);
    trailBtn.addEventListener('click', () => this.toggleTrail());

    // 설정 버튼
    const settingsBtn = document.getElementById(`settings-btn-${this.containerId}`);
    settingsBtn.addEventListener('click', () => this.showSettings());

    // 모드 선택기
    const modeSelect = document.getElementById(`mode-select-${this.containerId}`);
    modeSelect.addEventListener('change', (event) => {
      this.setRenderMode(event.target.value);
    });

    this.logger.debug('이벤트 핸들러 설정 완료');
  }

  setupPoseServiceSubscription() {
    // 포즈 업데이트 구독
    const unsubscribePose = poseService.subscribeToPoseUpdates((update) => {
      this.handlePoseUpdate(update);
    });

    this.unsubscribeFunctions.push(unsubscribePose);
    this.logger.debug('포즈 서비스 구독 설정 완료');
  }

  handlePoseUpdate(update) {
    try {
      switch (update.type) {
        case 'pose_update':
          this.state.lastPoseData = update.data;
          this.state.frameCount++;
          this.updateTrail(update.data);
          this.renderPoseData(update.data);
          this.updateStats();
          this.notifyCallback('onPoseUpdate', update.data);
          break;

        case 'connected':
          this.setConnectionState('connected');
          this.clearError();
          break;

        case 'disconnected':
          this.setConnectionState('disconnected');
          break;

        case 'connecting':
          this.setConnectionState('connecting');
          break;

        case 'connection_state':
          this.setConnectionState(update.state);
          break;

        case 'error':
          this.setConnectionState('error');
          this.showError(update.error?.message || '연결 오류');
          this.notifyCallback('onError', update.error);
          break;

        default:
          this.logger.debug('처리되지 않은 포즈 업데이트 유형', { type: update.type });
      }
    } catch (error) {
      this.logger.error('포즈 업데이트 처리 중 오류 발생', { error: error.message, update });
      this.showError(`업데이트 오류: ${error.message}`);
    }
  }

  renderPoseData(poseData) {
    if (!this.renderer || !this.state.isActive) {
      return;
    }

    try {
      // 잔차 표시가 활성화된 경우 현재 프레임 이전에 잔차 렌더링
      if (this.showTrail && this.poseTrail.length > 1) {
        // renderer.render()는 캔버스를 초기화하므로, 
        // 초기화 직후의 캔버스 컨텍스트에 접근하여 잔차를 먼저 그립니다.
        // 렌더링 흐름을 제어함: 초기화 -> 잔차 -> 현재 프레임.
        this.renderer.clearCanvas();
        this.renderTrail(this.renderer.ctx);
        // 다시 초기화하지 않고 현재 프레임 렌더링
        this.renderCurrentFrameNoClean(poseData);
      } else {
        this.renderer.render(poseData, {
          frameCount: this.state.frameCount,
          connectionState: this.state.connectionState
        });
      }
    } catch (error) {
      this.logger.error('렌더링 오류', { error: error.message });
      this.showError(`렌더링 오류: ${error.message}`);
    }
  }

  renderCurrentFrameNoClean(poseData) {
    // 캔버스를 지우지 않고 렌더러의 렌더링 로직을 호출합니다.
    // 일시적으로 clearCanvas를 빈 함수로 대체했다가 복구합니다.
    const origClear = this.renderer.clearCanvas.bind(this.renderer);
    this.renderer.clearCanvas = () => {}; // 아무 일도 하지 않음
    try {
      this.renderer.render(poseData, {
        frameCount: this.state.frameCount,
        connectionState: this.state.connectionState
      });
    } finally {
      this.renderer.clearCanvas = origClear;
    }
  }

  setConnectionState(state) {
    if (this.state.connectionState !== state) {
      this.logger.debug('연결 상태 변경됨', { from: this.state.connectionState, to: state });
      this.state.connectionState = state;
      this.updateConnectionIndicator();
      this.updateControls();
      this.notifyCallback('onConnectionChange', state);
    }
  }

  updateConnectionIndicator() {
    const indicator = document.getElementById(`status-indicator-${this.containerId}`);
    const text = document.getElementById(`status-text-${this.containerId}`);

    if (indicator && text) {
      indicator.className = `status-indicator ${this.state.connectionState}`;
      text.textContent = this.state.connectionState.charAt(0).toUpperCase() + 
                        this.state.connectionState.slice(1);
    }
  }

  updateControls() {
    const startBtn = document.getElementById(`start-btn-${this.containerId}`);
    const stopBtn = document.getElementById(`stop-btn-${this.containerId}`);
    const reconnectBtn = document.getElementById(`reconnect-btn-${this.containerId}`);

    if (startBtn && stopBtn && reconnectBtn) {
      const isConnected = this.state.connectionState === 'connected';
      const isActive = this.state.isActive;

      startBtn.disabled = isActive || isConnected;
      stopBtn.disabled = !isActive;
      reconnectBtn.disabled = !isActive || this.state.connectionState === 'connecting';
    }
  }

  updateStats() {
    if (!this.config.enableStats) return;

    const statsEl = document.getElementById(`stats-${this.containerId}`);
    if (!statsEl) return;

    const uptime = Math.round((Date.now() - this.state.startTime) / 1000);
    const fps = this.renderer.getPerformanceMetrics().averageFps;
    const persons = this.state.lastPoseData?.persons?.length || 0;
    const zones = Object.keys(this.state.lastPoseData?.zone_summary || {}).length;

    // XSS 방지를 위해 innerHTML 대신 textContent 사용
    statsEl.textContent = '';
    const lines = [
      `연결 상태: ${this.state.connectionState}`,
      `프레임: ${this.state.frameCount}`,
      `FPS: ${fps.toFixed(1)}`,
      `인원수: ${persons}`,
      `구역 수: ${zones}`,
      `가동 시간: ${uptime}s`
    ];
    lines.forEach((line, index) => {
      if (index > 0) {
        statsEl.appendChild(document.createElement('br'));
      }
      const textNode = document.createTextNode(line);
      statsEl.appendChild(textNode);
    });
  }

  showError(message) {
    this.state.errorMessage = message;
    const errorEl = document.getElementById(`error-${this.containerId}`);
    if (errorEl) {
      errorEl.textContent = message;
      errorEl.style.display = 'block';
    }
    this.logger.error('컴포넌트 오류', { message });
  }

  clearError() {
    this.state.errorMessage = null;
    const errorEl = document.getElementById(`error-${this.containerId}`);
    if (errorEl) {
      errorEl.style.display = 'none';
    }
  }

  // 공개 API 메서드들
  async start() {
    try {
      this.logger.info('포즈 감지 시작 중');
      this.state.isActive = true;
      this.state.frameCount = 0;
      this.state.startTime = Date.now();
      
      this.clearError();
      this.updateControls();

      await poseService.startPoseStream({
        zoneIds: [this.config.zoneId],
        minConfidence: 0.3,
        maxFps: 30
      });

      this.notifyCallback('onStateChange', { isActive: true });
      this.logger.info('포즈 감지가 성공적으로 시작되었습니다');
    } catch (error) {
      this.logger.error('포즈 감지 시작 실패', { error: error.message });
      this.state.isActive = false;
      this.updateControls();
      this.showError(`시작 실패: ${error.message}`);
      this.notifyCallback('onError', error);
    }
  }

  stop() {
    try {
      this.logger.info('포즈 감지 중단 중');
      this.state.isActive = false;
      
      poseService.stopPoseStream();
      this.setConnectionState('disconnected');
      this.clearError();
      this.updateControls();

      // 캔버스 초기화
      if (this.renderer) {
        this.renderer.clearCanvas();
      }

      this.notifyCallback('onStateChange', { isActive: false });
      this.logger.info('포즈 감지 중단됨');
    } catch (error) {
      this.logger.error('포즈 감지 중단 오류', { error: error.message });
      this.showError(`중단 오류: ${error.message}`);
    }
  }

  async reconnect() {
    try {
      this.logger.info('포즈 스트림 재연결 시도 중');
      await poseService.reconnectStream();
    } catch (error) {
      this.logger.error('재연결 실패', { error: error.message });
      this.showError(`재연결 실패: ${error.message}`);
    }
  }

  setRenderMode(mode) {
    if (this.renderer) {
      this.renderer.setMode(mode);
      this.logger.info('렌더링 모드 변경됨', { mode });
    }
  }

  // --- 포즈 잔상(Trail) 메서드들 ---

  toggleTrail() {
    this.showTrail = !this.showTrail;
    const trailBtn = document.getElementById(`trail-btn-${this.containerId}`);
    if (trailBtn) {
      trailBtn.classList.toggle('active', this.showTrail);
      trailBtn.textContent = this.showTrail ? '\u25CB 잔상 켬' : '\u25CB 잔상';
    }
    if (!this.showTrail) {
      this.poseTrail = [];
    }
    this.logger.info('잔상 효과 토글됨', { showTrail: this.showTrail });
  }

  updateTrail(poseData) {
    if (!this.showTrail) return;
    if (!poseData || !poseData.persons || poseData.persons.length === 0) return;

    // 이 프레임의 모든 인원에 대해 키포인트를 깊은 복사하여 저장
    const frameKeypoints = poseData.persons.map(person => {
      if (!person.keypoints) return null;
      return person.keypoints.map(kp => ({
        x: kp.x,
        y: kp.y,
        confidence: kp.confidence
      }));
    }).filter(Boolean);

    if (frameKeypoints.length > 0) {
      this.poseTrail.push(frameKeypoints);
      if (this.poseTrail.length > this.maxTrailLength) {
        this.poseTrail.shift();
      }
    }
  }

  renderTrail(ctx) {
    if (!this.poseTrail || this.poseTrail.length < 2) return;

    const totalFrames = this.poseTrail.length;

    // 키포인트 색상 팔레트 (렌더러의 신체 부위 색상과 동일하게 설정)
    const kpColors = [
      '#ff0000', '#ff4500', '#ffa500', '#ffff00', '#adff2f',
      '#00ff00', '#00ff7f', '#00ffff', '#0080ff', '#0000ff',
      '#4000ff', '#8000ff', '#ff00ff', '#ff0080', '#ff0040',
      '#ff8080', '#ffb380'
    ];

    // 잔상에 포함된 각 프레임에 대해 반투명 키포인트와 궤적 선 렌더링
    // (마지막 프레임은 일반 파이프라인에서 렌더링하므로 제외)
    for (let frameIdx = 0; frameIdx < totalFrames - 1; frameIdx++) {
      const alpha = 0.1 + (frameIdx / totalFrames) * 0.7;
      const framePersons = this.poseTrail[frameIdx];
      const nextFramePersons = this.poseTrail[frameIdx + 1];

      framePersons.forEach((personKeypoints, personIdx) => {
        if (!personKeypoints) return;

        personKeypoints.forEach((kp, kpIdx) => {
          if (kp.confidence <= 0.1) return;

          const x = this.renderer.scaleX(kp.x);
          const y = this.renderer.scaleY(kp.y);
          const color = kpColors[kpIdx % kpColors.length];

          // 반투명 키포인트 점 그리기
          ctx.globalAlpha = alpha * 0.6;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(x, y, 2.5, 0, Math.PI * 2);
          ctx.fill();

          // 다음 프레임의 동일 키포인트까지 궤적 선 그리기
          if (nextFramePersons && nextFramePersons[personIdx]) {
            const nextKp = nextFramePersons[personIdx][kpIdx];
            if (nextKp && nextKp.confidence > 0.1) {
              const nx = this.renderer.scaleX(nextKp.x);
              const ny = this.renderer.scaleY(nextKp.y);

              ctx.globalAlpha = alpha * 0.4;
              ctx.strokeStyle = color;
              ctx.lineWidth = 1;
              ctx.beginPath();
              ctx.moveTo(x, y);
              ctx.lineTo(nx, ny);
              ctx.stroke();
            }
          }
        });
      });
    }

    // 알파 값 복구
    ctx.globalAlpha = 1.0;
  }

  // 데모 모드 토글
  toggleDemo() {
    if (this.demoState && this.demoState.isRunning) {
      this.stopDemo();
      this.updateDemoButton(false);
    } else {
      this.runDemo();
      this.updateDemoButton(true);
    }
  }

  // 데모 모드 - 애니메이션 테스트 포즈 데이터 렌더링
  runDemo() {
    this.logger.info('애니메이션 데모 모드 실행 중');
    
    // 기존 데모 애니메이션 중단
    this.stopDemo();
    
    // 데모를 위해 모든 시각적 요소 강제 활성화
    this.originalConfig = { ...this.renderer.config };
    this.renderer.updateConfig({
      showKeypoints: true,
      showSkeleton: true,
      showBoundingBox: true,
      showConfidence: true,
      confidenceThreshold: 0.1,
      keypointConfidenceThreshold: 0.1
    });

    // 애니메이션 상태 초기화
    this.demoState = {
      isRunning: true,
      frameCount: 0,
      startTime: Date.now(),
      animations: {
        person1: { type: 'walking', phase: 0, centerX: 150, centerY: 250 },
        person2: { type: 'waving', phase: 0, centerX: 350, centerY: 270 },
        person3: { type: 'dancing', phase: 0, centerX: 550, centerY: 260 }
      }
    };
    
    // 애니메이션 루프 시작
    this.startDemoAnimation();
    
    // 데모 알림 표시
    this.showDemoNotification('🎭 애니메이션 데모 활성화 - 걷기, 손 흔들기 및 춤추기');
  }

  stopDemo() {
    if (this.demoState && this.demoState.isRunning) {
      this.demoState.isRunning = false;
      if (this.demoAnimationFrame) {
        cancelAnimationFrame(this.demoAnimationFrame);
      }
      if (this.originalConfig) {
        this.renderer.updateConfig(this.originalConfig);
      }
      // 캔버스 초기화
      if (this.renderer) {
        this.renderer.clearCanvas();
      }
      this.logger.info('데모 중단됨');
    }
  }

  updateDemoButton(isRunning) {
    const demoBtn = document.getElementById(`demo-btn-${this.containerId}`);
    if (demoBtn) {
      demoBtn.textContent = isRunning ? '데모 중단' : '데모';
      demoBtn.style.background = isRunning ? '#dc3545' : '#6f42c1';
      demoBtn.style.borderColor = isRunning ? '#dc3545' : '#6f42c1';
    }
  }

  startDemoAnimation() {
    if (!this.demoState || !this.demoState.isRunning) return;

    this.demoState.frameCount++;
    const elapsed = (Date.now() - this.demoState.startTime) / 1000;
    
    // 애니메이션 포즈 데이터 생성
    const animatedPoseData = this.generateAnimatedPoseData(elapsed);
    
    // 애니메이션 데이터 렌더링
    this.renderPoseData(animatedPoseData);
    
    // 애니메이션 계속 실행
    this.demoAnimationFrame = requestAnimationFrame(() => this.startDemoAnimation());
  }

  generateAnimatedPoseData(time) {
    const persons = [];
    
    // 인원 1: 걷기 애니메이션
    const person1 = this.generateWalkingPerson(
      this.demoState.animations.person1.centerX,
      this.demoState.animations.person1.centerY,
      time * 2 // 걷기 속도
    );
    persons.push(person1);
    
    // 인원 2: 손 흔들기 애니메이션
    const person2 = this.generateWavingPerson(
      this.demoState.animations.person2.centerX,
      this.demoState.animations.person2.centerY,
      time * 3 // 손 흔들기 속도
    );
    persons.push(person2);
    
    // 인원 3: 춤추기 애니메이션
    const person3 = this.generateDancingPerson(
      this.demoState.animations.person3.centerX,
      this.demoState.animations.person3.centerY,
      time * 2.5 // 춤추기 속도
    );
    persons.push(person3);
    
    return {
      timestamp: new Date().toISOString(),
      frame_id: `demo_frame_${this.demoState.frameCount.toString().padStart(6, '0')}`,
      persons: persons,
      zone_summary: {
        demo_zone: persons.length
      },
      processing_time_ms: 12 + Math.random() * 8,
      metadata: {
        mock_data: true,
        source: 'animated_demo',
        fps: Math.round(this.demoState.frameCount / ((Date.now() - this.demoState.startTime) / 1000))
      }
    };
  }

  generateWalkingPerson(centerX, centerY, time) {
    // 걷기 사이클 파라미터
    const walkCycle = Math.sin(time) * 0.3;
    const stepPhase = Math.sin(time * 2) * 0.2;
    
    // 걷기 동작을 위한 기본 키포인트 위치
    const keypoints = [
      // 머리 (코, 눈, 귀) - 약간의 위아래 움직임
      { x: centerX, y: centerY - 80 + Math.sin(time * 4) * 2, confidence: 0.95 },
      { x: centerX - 8, y: centerY - 85 + Math.sin(time * 4) * 2, confidence: 0.92 },
      { x: centerX + 8, y: centerY - 85 + Math.sin(time * 4) * 2, confidence: 0.93 },
      { x: centerX - 15, y: centerY - 82 + Math.sin(time * 4) * 2, confidence: 0.88 },
      { x: centerX + 15, y: centerY - 82 + Math.sin(time * 4) * 2, confidence: 0.89 },
      
      // 어깨 - 미세한 움직임
      { x: centerX - 35 + walkCycle * 5, y: centerY - 40 + Math.sin(time * 4) * 1, confidence: 0.94 },
      { x: centerX + 35 - walkCycle * 5, y: centerY - 40 + Math.sin(time * 4) * 1, confidence: 0.95 },
      
      // 팔꿈치 - 팔 휘두르기
      { x: centerX - 25 + walkCycle * 20, y: centerY + 10 + walkCycle * 10, confidence: 0.91 },
      { x: centerX + 25 - walkCycle * 20, y: centerY + 10 - walkCycle * 10, confidence: 0.92 },
      
      // 손목 - 팔꿈치를 따라감
      { x: centerX - 15 + walkCycle * 25, y: centerY + 55 + walkCycle * 15, confidence: 0.87 },
      { x: centerX + 15 - walkCycle * 25, y: centerY + 55 - walkCycle * 15, confidence: 0.88 },
      
      // 엉덩이 - 미세한 움직임
      { x: centerX - 18 + walkCycle * 3, y: centerY + 60, confidence: 0.96 },
      { x: centerX + 18 - walkCycle * 3, y: centerY + 60, confidence: 0.96 },
      
      // 무릎 - 걷는 동작
      { x: centerX - 20 + stepPhase * 15, y: centerY + 120 - Math.abs(stepPhase) * 10, confidence: 0.93 },
      { x: centerX + 20 - stepPhase * 15, y: centerY + 120 - Math.abs(-stepPhase) * 10, confidence: 0.94 },
      
      // 발목 - 발 배치
      { x: centerX - 22 + stepPhase * 20, y: centerY + 180, confidence: 0.90 },
      { x: centerX + 22 - stepPhase * 20, y: centerY + 180, confidence: 0.91 }
    ];
    
    return {
      person_id: 'demo_walker',
      confidence: 0.94 + Math.sin(time) * 0.03,
      bbox: this.calculateBoundingBox(keypoints),
      keypoints: keypoints,
      zone_id: 'demo_zone',
      activity: 'walking'
    };
  }

  generateWavingPerson(centerX, centerY, time) {
    // 손 흔들기 파라미터
    const wavePhase = Math.sin(time) * 0.8;
    const armWave = Math.sin(time * 1.5) * 30;
    
    const keypoints = [
      // 머리 - 안정적
      { x: centerX, y: centerY - 80, confidence: 0.96 },
      { x: centerX - 8, y: centerY - 85, confidence: 0.94 },
      { x: centerX + 8, y: centerY - 85, confidence: 0.94 },
      { x: centerX - 15, y: centerY - 82, confidence: 0.90 },
      { x: centerX + 15, y: centerY - 82, confidence: 0.91 },
      
      // 어깨
      { x: centerX - 35, y: centerY - 40, confidence: 0.95 },
      { x: centerX + 35, y: centerY - 40, confidence: 0.95 },
      
      // 팔꿈치 - 왼팔은 안정적, 오른팔은 흔들림
      { x: centerX - 55, y: centerY + 10, confidence: 0.92 },
      { x: centerX + 65 + armWave * 0.3, y: centerY - 10 - Math.abs(armWave) * 0.5, confidence: 0.93 },
      
      // 손목 - 역동적인 흔들기 동작
      { x: centerX - 60, y: centerY + 60, confidence: 0.88 },
      { x: centerX + 45 + armWave, y: centerY - 30 - Math.abs(armWave) * 0.8, confidence: 0.89 },
      
      // 엉덩이 - 안정적
      { x: centerX - 18, y: centerY + 60, confidence: 0.97 },
      { x: centerX + 18, y: centerY + 60, confidence: 0.97 },
      
      // 무릎 - 미세한 움직임
      { x: centerX - 20, y: centerY + 120 + Math.sin(time * 0.5) * 5, confidence: 0.94 },
      { x: centerX + 20, y: centerY + 120 + Math.sin(time * 0.5) * 5, confidence: 0.95 },
      
      // 발목 - 안정적
      { x: centerX - 22, y: centerY + 180, confidence: 0.92 },
      { x: centerX + 22, y: centerY + 180, confidence: 0.93 }
    ];
    
    return {
      person_id: 'demo_waver',
      confidence: 0.91 + Math.sin(time * 0.7) * 0.05,
      bbox: this.calculateBoundingBox(keypoints),
      keypoints: keypoints,
      zone_id: 'demo_zone',
      activity: 'waving'
    };
  }

  generateDancingPerson(centerX, centerY, time) {
    // 춤추기 파라미터 - 보다 복잡한 움직임
    const dancePhase1 = Math.sin(time * 1.2) * 0.6;
    const dancePhase2 = Math.cos(time * 1.8) * 0.4;
    const bodyBob = Math.sin(time * 3) * 8;
    const hipSway = Math.sin(time * 1.5) * 15;
    
    const keypoints = [
      // 머리 - 춤추는 흔들림
      { x: centerX + dancePhase1 * 5, y: centerY - 80 + bodyBob, confidence: 0.96 },
      { x: centerX - 8 + dancePhase1 * 5, y: centerY - 85 + bodyBob, confidence: 0.94 },
      { x: centerX + 8 + dancePhase1 * 5, y: centerY - 85 + bodyBob, confidence: 0.94 },
      { x: centerX - 15 + dancePhase1 * 5, y: centerY - 82 + bodyBob, confidence: 0.90 },
      { x: centerX + 15 + dancePhase1 * 5, y: centerY - 82 + bodyBob, confidence: 0.91 },
      
      // 어깨 - 춤추는 동작
      { x: centerX - 35 + dancePhase1 * 10, y: centerY - 40 + bodyBob * 0.5, confidence: 0.95 },
      { x: centerX + 35 + dancePhase2 * 10, y: centerY - 40 + bodyBob * 0.5, confidence: 0.95 },
      
      // 팔꿈치 - 양팔 모두 춤추는 중
      { x: centerX - 45 + dancePhase1 * 25, y: centerY + 0 + dancePhase1 * 20, confidence: 0.92 },
      { x: centerX + 45 + dancePhase2 * 25, y: centerY + 0 + dancePhase2 * 20, confidence: 0.93 },
      
      // 손목 - 표현력 있는 팔 동작
      { x: centerX - 40 + dancePhase1 * 35, y: centerY + 50 + dancePhase1 * 30, confidence: 0.88 },
      { x: centerX + 40 + dancePhase2 * 35, y: centerY + 50 + dancePhase2 * 30, confidence: 0.89 },
      
      // 엉덩이 - 춤추는 흔들림
      { x: centerX - 18 + hipSway * 0.3, y: centerY + 60 + bodyBob * 0.3, confidence: 0.97 },
      { x: centerX + 18 + hipSway * 0.3, y: centerY + 60 + bodyBob * 0.3, confidence: 0.97 },
      
      // 무릎 - 춤추는 스텝
      { x: centerX - 20 + hipSway * 0.5 + Math.sin(time * 2.5) * 10, y: centerY + 120 + Math.abs(Math.sin(time * 2.5)) * 15, confidence: 0.94 },
      { x: centerX + 20 + hipSway * 0.5 + Math.cos(time * 2.5) * 10, y: centerY + 120 + Math.abs(Math.cos(time * 2.5)) * 15, confidence: 0.95 },
      
      // 발목 - 발 위치 선정
      { x: centerX - 22 + hipSway * 0.6 + Math.sin(time * 2.5) * 12, y: centerY + 180, confidence: 0.92 },
      { x: centerX + 22 + hipSway * 0.6 + Math.cos(time * 2.5) * 12, y: centerY + 180, confidence: 0.93 }
    ];
    
    return {
      person_id: 'demo_dancer',
      confidence: 0.89 + Math.sin(time * 1.3) * 0.07,
      bbox: this.calculateBoundingBox(keypoints),
      keypoints: keypoints,
      zone_id: 'demo_zone',
      activity: 'dancing'
    };
  }

  calculateBoundingBox(keypoints) {
    const validPoints = keypoints.filter(kp => kp.confidence > 0.1);
    if (validPoints.length === 0) return { x: 0, y: 0, width: 50, height: 50 };
    
    const xs = validPoints.map(kp => kp.x);
    const ys = validPoints.map(kp => kp.y);
    
    const minX = Math.min(...xs) - 10;
    const maxX = Math.max(...xs) + 10;
    const minY = Math.min(...ys) - 10;
    const maxY = Math.max(...ys) + 10;
    
    return {
      x: minX,
      y: minY,
      width: maxX - minX,
      height: maxY - minY
    };
  }

  generateDemoKeypoints(centerX, centerY) {
    // COCO 키포인트 순서: 코, 왼눈, 오른눈, 왼쪽귀, 오른쪽귀,
    // 왼쪽어깨, 오른쪽어깨, 왼쪽팔꿈치, 오른쪽팔꿈치, 왼쪽손목, 오른쪽손목,
    // 왼쪽엉덩이, 오른쪽엉덩이, 왼쪽무릎, 오른쪽무릎, 왼쪽발목, 오른쪽발목
    const offsets = [
      [0, -80],     // 코
      [-10, -90],   // 왼눈
      [10, -90],    // 오른눈
      [-20, -85],   // 왼쪽귀
      [20, -85],    // 오른쪽귀
      [-40, -40],   // 왼쪽어깨
      [40, -40],    // 오른쪽어깨
      [-60, 10],    // 왼쪽팔꿈치
      [60, 10],     // 오른쪽팔꿈치
      [-65, 60],    // 왼쪽손목
      [65, 60],     // 오른쪽손목
      [-20, 60],    // 왼쪽엉덩이
      [20, 60],     // 오른쪽엉덩이
      [-25, 120],   // 왼쪽무릎
      [25, 120],    // 오른쪽무릎
      [-25, 180],   // 왼쪽발목
      [25, 180]     // 오른쪽발목
    ];
    
    return offsets.map(([dx, dy]) => ({
      x: centerX + dx,
      y: centerY + dy,
      confidence: 0.8 + (Math.random() * 0.2)
    }));
  }

  showDemoNotification(message = '🎭 데모 모드 활성화됨') {
    const notification = document.createElement('div');
    notification.style.cssText = `
      position: absolute;
      top: 10px;
      left: 10px;
      background: rgba(111, 66, 193, 0.9);
      color: white;
      padding: 10px 15px;
      border-radius: 4px;
      font-size: 14px;
      z-index: 20;
      pointer-events: none;
      box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    `;
    notification.textContent = message;
    
    const overlay = document.getElementById(`overlay-${this.containerId}`);
    
    // 기존 알림들 제거
    const existingNotifications = overlay.querySelectorAll('div[style*="background: rgba(111, 66, 193"]');
    existingNotifications.forEach(n => n.remove());
    
    overlay.appendChild(notification);
    
    // 3초 후 알림 제거
    setTimeout(() => {
      if (notification.parentNode) {
        notification.parentNode.removeChild(notification);
      }
    }, 3000);
  }

  // 설정 메서드들
  updateConfig(newConfig) {
    this.config = { ...this.config, ...newConfig };
    
    if (this.renderer) {
      this.renderer.updateConfig(newConfig);
    }
    
    this.logger.debug('컴포넌트 설정 업데이트 완료', { config: this.config });
  }

  // 콜백 관리
  setCallback(eventName, callback) {
    if (eventName in this.callbacks) {
      this.callbacks[eventName] = callback;
    }
  }

  notifyCallback(eventName, data) {
    if (this.callbacks[eventName]) {
      try {
        this.callbacks[eventName](data);
      } catch (error) {
        this.logger.error('콜백 실행 오류', { eventName, error: error.message });
      }
    }
  }

  // 유틸리티 메서드들
  getState() {
    return { ...this.state };
  }

  getPerformanceMetrics() {
    return this.renderer ? this.renderer.getPerformanceMetrics() : null;
  }

  exportFrame(format = 'png') {
    return this.renderer ? this.renderer.exportFrame(format) : null;
  }

  // 디버깅을 위한 테스트 도형 렌더링
  renderTestShape() {
    if (this.renderer) {
      this.renderer.renderTestShape();
    }
  }

  // 설정 모달 표시
  showSettings() {
    this.logger.info('설정 모달 여는 중');
    
    if (!this.settingsPanel) {
      this.createSettingsModal();
    }
    
    this.settingsPanel.show();
  }

  createSettingsModal() {
    // 설정 패널을 위한 임시 컨테이너 생성
    const modalContainer = document.createElement('div');
    modalContainer.id = `settings-modal-${this.containerId}`;
    modalContainer.className = 'settings-modal-wrapper';
    modalContainer.innerHTML = `
      <div class="settings-modal-overlay">
        <div class="settings-modal-dialog">
          <div class="settings-modal-header">
            <h2>⚙️ 포즈 감지 설정</h2>
            <button class="settings-modal-close" type="button">×</button>
          </div>
          <div class="settings-modal-body" id="settings-container-${this.containerId}">
            <!-- 설정 패널이 여기에 삽입됨 -->
          </div>
        </div>
      </div>
    `;
    
    document.body.appendChild(modalContainer);
    
    // 모달 내부에 설정 패널 생성
    this.settingsPanel = new SettingsPanel(`settings-container-${this.containerId}`, {
      enableAdvancedSettings: true,
      enableDebugControls: true,
      enableExportFeatures: true,
      allowConfigPersistence: true,
      initialSettings: this.getInitialSettings()
    });
    
    // 설정 패널 콜백 설정
    this.settingsPanel.setCallback('onSettingsChange', (data) => {
      this.handleSettingsChange(data);
    });
    
    this.settingsPanel.setCallback('onRenderModeChange', (mode) => {
      this.setRenderMode(mode);
    });
    
    // 모달 이벤트 핸들러 설정
    this.setupModalEventHandlers(modalContainer);
    
    // 모달 스타일 추가
    this.addModalStyles();
    
    // 모달에 표시/숨김 메서드 추가
    modalContainer.show = () => {
      modalContainer.style.display = 'flex';
      modalContainer.classList.add('active');
      document.body.style.overflow = 'hidden';
    };
    
    modalContainer.hide = () => {
      modalContainer.style.display = 'none';
      modalContainer.classList.remove('active');
      document.body.style.overflow = '';
    };
    
    this.settingsPanel.show = () => modalContainer.show();
    this.settingsPanel.hide = () => modalContainer.hide();
    
    this.logger.debug('설정 모달 생성 완료');
  }

  setupModalEventHandlers(modalContainer) {
    // 닫기 버튼
    const closeBtn = modalContainer.querySelector('.settings-modal-close');
    closeBtn.addEventListener('click', () => {
      this.settingsPanel.hide();
    });
    
    // 오버레이 클릭 시 닫기
    const overlay = modalContainer.querySelector('.settings-modal-overlay');
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) {
        this.settingsPanel.hide();
      }
    });
    
    // ESC 키로 닫기
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modalContainer.classList.contains('active')) {
        this.settingsPanel.hide();
      }
    });
  }

  addModalStyles() {
    if (document.querySelector('#pose-canvas-modal-styles')) return;
    
    const style = document.createElement('style');
    style.id = 'pose-canvas-modal-styles';
    style.textContent = `
      .settings-modal-wrapper {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        z-index: 10000;
        display: none;
        opacity: 0;
        transition: opacity 0.3s ease;
      }

      .settings-modal-wrapper.active {
        opacity: 1;
      }

      .settings-modal-overlay {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: rgba(0, 0, 0, 0.6);
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 20px;
        backdrop-filter: blur(5px);
      }

      .settings-modal-dialog {
        background: white;
        border-radius: 12px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        width: 100%;
        max-width: 800px;
        max-height: 90vh;
        overflow: hidden;
        transform: scale(0.9);
        transition: transform 0.3s ease;
        display: flex;
        flex-direction: column;
      }

      .settings-modal-wrapper.active .settings-modal-dialog {
        transform: scale(1);
      }

      .settings-modal-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 20px 24px;
        border-bottom: 1px solid #e9ecef;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
      }

      .settings-modal-header h2 {
        margin: 0;
        font-size: 20px;
        font-weight: 600;
      }

      .settings-modal-close {
        background: rgba(255, 255, 255, 0.2);
        border: none;
        color: white;
        font-size: 24px;
        cursor: pointer;
        padding: 8px;
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: all 0.2s ease;
        backdrop-filter: blur(10px);
      }

      .settings-modal-close:hover {
        background: rgba(255, 255, 255, 0.3);
        transform: scale(1.1);
      }

      .settings-modal-body {
        flex: 1;
        overflow-y: auto;
        padding: 0;
      }

      /* 모달용 설정 패널 스타일 덮어쓰기 */
      .settings-modal-body .settings-panel {
        border: none;
        border-radius: 0;
        box-shadow: none;
      }

      .settings-modal-body .settings-header {
        display: none;
      }

      .settings-modal-body .settings-content {
        max-height: none;
        padding: 24px;
      }

      /* 모달용 커스텀 스크롤바 */
      .settings-modal-body::-webkit-scrollbar {
        width: 8px;
      }

      .settings-modal-body::-webkit-scrollbar-track {
        background: #f1f1f1;
        border-radius: 4px;
      }

      .settings-modal-body::-webkit-scrollbar-thumb {
        background: #c1c1c1;
        border-radius: 4px;
      }

      .settings-modal-body::-webkit-scrollbar-thumb:hover {
        background: #a8a8a8;
      }

      /* 모바일 대응 */
      @media (max-width: 768px) {
        .settings-modal-overlay {
          padding: 10px;
        }
        
        .settings-modal-dialog {
          max-width: 100%;
          max-height: 95vh;
        }
        
        .settings-modal-header {
          padding: 15px 20px;
        }
        
        .settings-modal-body .settings-content {
          padding: 20px;
        }
      }
    `;
    
    document.head.appendChild(style);
  }

  getInitialSettings() {
    return {
      // 현재 렌더러 설정 가져오기
      ...(this.renderer ? this.renderer.getConfig() : {}),
      // 기타 관련 설정 추가
      currentZone: this.config.zoneId || 'zone_1',
      maxFps: 30,
      autoReconnect: true,
      connectionTimeout: 10000
    };
  }

  handleSettingsChange(data) {
    this.logger.debug('설정 변경됨', data);
    
    if (data.settings && this.renderer) {
      // 렌더링 설정 적용
      const renderConfig = {
        mode: data.settings.renderMode,
        showKeypoints: data.settings.showKeypoints,
        showSkeleton: data.settings.showSkeleton,
        showBoundingBox: data.settings.showBoundingBox,
        showConfidence: data.settings.showConfidence,
        showZones: data.settings.showZones,
        showDebugInfo: data.settings.showDebugInfo,
        skeletonColor: data.settings.skeletonColor,
        keypointColor: data.settings.keypointColor,
        boundingBoxColor: data.settings.boundingBoxColor,
        confidenceThreshold: data.settings.confidenceThreshold,
        keypointConfidenceThreshold: data.settings.keypointConfidenceThreshold,
        enableSmoothing: data.settings.enableSmoothing
      };
      
      this.renderer.updateConfig(renderConfig);
      this.logger.info('설정에 따라 렌더러 설정이 업데이트되었습니다');
    }
  }

  // 자원 정리
  dispose() {
    this.logger.info('PoseDetectionCanvas 컴포넌트 폐기 중');
    
    try {
      // 포즈 감지 중단
      if (this.state.isActive) {
        this.stop();
      }

      // 데모 애니메이션 중단
      this.stopDemo();

      // 설정 패널 폐기
      if (this.settingsPanel) {
        this.settingsPanel.dispose();
        const modalContainer = document.getElementById(`settings-modal-${this.containerId}`);
        if (modalContainer) {
          modalContainer.remove();
        }
      }

      // 포즈 서비스 구독 해제
      this.unsubscribeFunctions.forEach(unsubscribe => unsubscribe());
      this.unsubscribeFunctions = [];

      // 리사이즈 옵저버 정리
      if (this.resizeObserver) {
        this.resizeObserver.disconnect();
      }

      // DOM 비우기
      if (this.container) {
        this.container.innerHTML = '';
      }

      this.logger.info('PoseDetectionCanvas 컴포넌트가 성공적으로 폐기되었습니다');
    } catch (error) {
      this.logger.error('폐기 중 오류 발생', { error: error.message });
    }
  }
}
