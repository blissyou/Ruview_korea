// 라이브 데모 탭 컴포넌트 - 향상된 버전

import { PoseDetectionCanvas } from './PoseDetectionCanvas.js';
import { poseService } from '../services/pose.service.js';
import { streamService } from '../services/stream.service.js';
import { wsService } from '../services/websocket.service.js';
import { sensingService } from '../services/sensing.service.js';

// 선택적 서비스 - 모듈 그래프 블로킹을 피하기 위해 init()에서 지연 로딩됨
let modelService = null;
let trainingService = null;

export class LiveDemoTab {
  constructor(containerElement) {
    this.container = containerElement;
    this.state = {
      isActive: false,
      connectionState: 'disconnected',
      currentZone: 'zone_1',
      debugMode: false,
      autoReconnect: true,
      renderMode: 'skeleton',
      // 'unknown' | 'signal_derived' | 'model_inference'
      poseSource: 'unknown'
    };
    
    this.components = {
      poseCanvas: null,
      settingsPanel: null
    };
    
    this.metrics = {
      startTime: null,
      frameCount: 0,
      errorCount: 0,
      lastUpdate: null,
      connectionAttempts: 0
    };
    
    // 모델 제어 상태
    this.modelState = {
      models: [],
      activeModelId: null,
      activeModelInfo: null,
      loraProfiles: [],
      selectedLoraProfile: null,
      loading: false
    };

    // 훈련 상태
    this.trainingState = {
      status: 'idle',       // 'idle' | 'training' | 'recording'
      epoch: 0,
      totalEpochs: 0,
      showTrainingPanel: false
    };

    // A/B 분할 뷰(Split view) 상태
    this.splitViewActive = false;

    this.subscriptions = [];
    this.logger = this.createLogger();
    
    // 설정
    this.config = {
      defaultZone: 'zone_1',
      reconnectDelay: 3000,
      healthCheckInterval: 10000,
      maxConnectionAttempts: 5,
      enablePerformanceMonitoring: true
    };
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[LIVEDEMO-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[LIVEDEMO-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[LIVEDEMO-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[LIVEDEMO-ERROR]', new Date().toISOString(), ...args)
    };
  }

  // 컴포넌트 초기화
  async init() {
    try {
      this.logger.info('LiveDemoTab 컴포넌트 초기화 중');

      // 선택적 서비스 로드 (비차단 방식)
      try {
        const mod = await import('../services/model.service.js');
        modelService = mod.modelService;
      } catch (e) { /* 모델 기능 비활성화 */ }
      try {
        const mod = await import('../services/training.service.js');
        trainingService = mod.trainingService;
      } catch (e) { /* 훈련 기능 비활성화 */ }

      // 향상된 DOM 구조 생성
      this.createEnhancedStructure();
      
      // 포즈 감지 캔버스 초기화
      this.initializePoseCanvas();
      
      // 컨트롤 및 이벤트 핸들러 설정
      this.setupEnhancedControls();
      
      // 모니터링 및 헬스 체크 설정
      this.setupMonitoring();
      
      // 초기화 시 사용 가능한 모델 목록 가져오기
      this.fetchModels();

      // 모델/훈련 이벤트 리스너 설정
      this.setupServiceListeners();

      // UI 상태 초기화
      this.updateUI();

      // 백엔드 연결 가능 시 포즈 감지 자동 시작
      // 지연 후 확인 (센싱 WS가 아직 연결 중일 수 있음)
      this._autoStartOnce = false;
      const tryAutoStart = () => {
        if (this._autoStartOnce || this.state.isActive) return;
        const ds = sensingService.dataSource;
        if (ds === 'live' || ds === 'server-simulated') {
          this._autoStartOnce = true;
          this.logger.info('포즈 감지 자동 시작 (데이터 소스: ' + ds + ')');
          this.startDemo();
        }
      };
      setTimeout(tryAutoStart, 2000);
      // 나중에 서버가 연결되는 경우를 대비해 센싱 상태 변경 리슨
      this._autoStartUnsub = sensingService.onStateChange(tryAutoStart);

      this.logger.info('LiveDemoTab 컴포넌트 초기화 완료');
    } catch (error) {
      this.logger.error('LiveDemoTab 초기화 실패', { error: error.message });
      this.showError(`초기화 실패: ${error.message}`);
    }
  }

  createEnhancedStructure() {
    // 구조 재구축 필요 여부 확인
    const existingCanvas = this.container.querySelector('#pose-detection-main');
    if (!existingCanvas) {
      // 존재하지 않는 경우 향상된 구조 생성
      const enhancedHTML = `
        <div class="live-demo-enhanced">
          <!-- 데이터 소스 배너 — 라이브/시뮬레이션 상태를 나타내는 주요 표시기 -->
          <div id="demo-source-banner" class="demo-source-banner demo-source-unknown" role="status" aria-live="polite">
            데이터 소스 감지 중...
          </div>

          <div class="demo-header">
            <div class="demo-title">
              <h2>실시간 인체 포즈 감지</h2>
              <div class="demo-status">
                <span class="status-indicator" id="demo-status-indicator"></span>
                <span class="status-text" id="demo-status-text">준비 완료</span>
              </div>
            </div>
            <div class="demo-controls">
              <button class="btn btn--primary" id="start-enhanced-demo">감지 시작</button>
              <button class="btn btn--secondary" id="stop-enhanced-demo" disabled>감지 중단</button>
              <button class="btn btn--accent" id="run-offline-demo">데모 실행</button>
              <button class="btn btn--primary" id="toggle-debug">디버그 모드</button>
              <select class="zone-select" id="zone-selector">
                <option value="zone_1">구역 1</option>
                <option value="zone_2">구역 2</option>
                <option value="zone_3">구역 3</option>
              </select>
            </div>
          </div>
          
          <div class="demo-content">
            <div class="demo-main">
              <div id="pose-detection-main" class="pose-detection-container"></div>
            </div>
            
            <div class="demo-sidebar">
              <div class="metrics-panel">
                <h4>성능 메트릭</h4>
                <div class="metric">
                  <label>연결 상태:</label>
                  <span id="connection-status">연결 끊김</span>
                </div>
                <div class="metric">
                  <label>처리된 프레임:</label>
                  <span id="frame-count">0</span>
                </div>
                <div class="metric">
                  <label>가동 시간:</label>
                  <span id="uptime">0s</span>
                </div>
                <div class="metric">
                  <label>에러 수:</label>
                  <span id="error-count">0</span>
                </div>
                <div class="metric">
                  <label>마지막 업데이트:</label>
                  <span id="last-update">없음</span>
                </div>
              </div>
              
              <div class="pose-source-panel">
                <h4>추정 모드</h4>
                <div class="pose-source-indicator" id="pose-source-indicator">
                  <span class="pose-source-badge pose-source-unknown" id="pose-source-badge">알 수 없음</span>
                  <p class="pose-source-description" id="pose-source-description">
                    첫 프레임 대기 중...
                  </p>
                </div>
              </div>

              <div class="model-control-panel" id="model-control-panel">
                <h4>모델 제어</h4>
                <div class="setting-row-ld">
                  <label class="ld-label">모델:</label>
                  <select class="ld-select" id="model-selector">
                    <option value="">신호 기반 추정 (모델 없음)</option>
                  </select>
                </div>
                <div class="model-info-row" id="model-active-info" style="display: none;">
                  <span class="ld-label" id="model-active-name"></span>
                  <span class="model-pck-badge" id="model-active-pck"></span>
                </div>
                <div class="setting-row-ld" id="lora-profile-row" style="display: none;">
                  <label class="ld-label">LoRA 프로필:</label>
                  <select class="ld-select" id="lora-profile-selector">
                    <option value="">없음</option>
                  </select>
                </div>
                <div class="model-actions">
                  <button class="btn-ld btn-ld-accent" id="load-model-btn">모델 로드</button>
                  <button class="btn-ld btn-ld-muted" id="unload-model-btn" disabled>언로드</button>
                </div>
                <div class="model-status-text" id="model-status-text">로드된 모델 없음</div>
              </div>

              <div class="split-view-panel">
                <div class="setting-row-ld">
                  <label class="ld-label">비교: 신호 vs 모델</label>
                  <button class="btn-ld btn-ld-toggle" id="split-view-toggle" disabled>꺼짐</button>
                </div>
              </div>

              <div class="training-quick-panel" id="training-quick-panel">
                <h4>훈련</h4>
                <div class="training-status-row">
                  <span class="training-status-badge" id="training-status-badge">대기 중</span>
                </div>
                <div class="training-actions">
                  <button class="btn-ld btn-ld-accent" id="open-training-panel-btn">훈련 패널 열기</button>
                  <button class="btn-ld btn-ld-muted" id="quick-record-btn">60초 녹화</button>
                </div>
              </div>

              <div class="setup-guide-panel">
                <h4>설치 가이드</h4>
                <div class="setup-levels">
                  <div class="setup-level">
                    <span class="setup-level-icon">1x</span>
                    <div class="setup-level-info">
                      <strong>1 ESP32 + 1 AP</strong>
                      <p>존재 여부, 호흡, 큰 움직임</p>
                    </div>
                  </div>
                  <div class="setup-level">
                    <span class="setup-level-icon">3x</span>
                    <div class="setup-level-info">
                      <strong>2-3 ESP32 노드</strong>
                      <p>신체 위치 파악, 움직임 방향</p>
                    </div>
                  </div>
                  <div class="setup-level">
                    <span class="setup-level-icon">4x+</span>
                    <div class="setup-level-info">
                      <strong>4개 이상 노드 + 학습 모델</strong>
                      <p>개별 사지 추적, 전체 포즈</p>
                    </div>
                  </div>
                </div>
                <p class="setup-note">
                  신호 기반 모드는 집계된 CSI 특징을 사용합니다.
                  사지별 추적을 위해서는 <code>--model path.rvf</code>로 
                  학습된 <code>.rvf</code> 모델을 로드하고 4개 이상의 센서를 사용하세요.
                </p>
              </div>

              <div class="health-panel">
                <h4>시스템 상태</h4>
                <div class="health-check">
                  <label>API 상태:</label>
                  <span id="api-health">알 수 없음</span>
                </div>
                <div class="health-check">
                  <label>WebSocket:</label>
                  <span id="websocket-health">알 수 없음</span>
                </div>
                <div class="health-check">
                  <label>포즈 서비스:</label>
                  <span id="pose-service-health">알 수 없음</span>
                </div>
              </div>
              
              <div class="debug-panel" id="debug-panel" style="display: none;">
                <h4>디버그 정보</h4>
                <div class="debug-actions">
                  <button class="btn btn-sm" id="force-reconnect">강제 재연결</button>
                  <button class="btn btn-sm" id="clear-errors">에러 초기화</button>
                  <button class="btn btn-sm" id="export-logs">로그 내보내기</button>
                </div>
                <div class="debug-info">
                  <textarea id="debug-output" readonly rows="8" cols="30"></textarea>
                </div>
              </div>
            </div>
          </div>
          
          <div class="demo-footer">
            <div class="error-display" id="error-display" style="display: none;"></div>
          </div>
        </div>
      `;
      
      this.container.innerHTML = enhancedHTML;
      this.addEnhancedStyles();
    }
  }

  addEnhancedStyles() {
    const style = document.createElement('style');
    style.textContent = `
      .live-demo-enhanced {
        display: flex;
        flex-direction: column;
        height: 100%;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
        background: #0a0f1a;
        color: #e0e0e0;
      }

      .demo-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 20px 24px;
        background: rgba(15, 20, 35, 0.95);
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 2px 20px rgba(0, 0, 0, 0.3);
        position: relative;
        z-index: 10;
      }

      .demo-title {
        display: flex;
        align-items: center;
        gap: 20px;
      }

      .demo-title h2 {
        margin: 0;
        color: #e0e0e0;
        font-size: 22px;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
      }

      .demo-status {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 16px;
        background: rgba(30, 40, 60, 0.8);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
      }

      .status-indicator {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #6c757d;
        transition: all 0.3s ease;
        box-shadow: 0 0 0 2px rgba(108, 117, 125, 0.2);
      }

      .status-indicator.active { 
        background: #28a745; 
        box-shadow: 0 0 0 2px rgba(40, 167, 69, 0.2), 0 0 8px rgba(40, 167, 69, 0.4);
      }
      .status-indicator.connecting { 
        background: #ffc107; 
        box-shadow: 0 0 0 2px rgba(255, 193, 7, 0.2), 0 0 8px rgba(255, 193, 7, 0.4);
        animation: pulse 1.5s ease-in-out infinite;
      }
      .status-indicator.error { 
        background: #dc3545; 
        box-shadow: 0 0 0 2px rgba(220, 53, 69, 0.2), 0 0 8px rgba(220, 53, 69, 0.4);
      }

      @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
      }

      .status-text {
        font-size: 13px;
        font-weight: 500;
        color: #b0b8c8;
      }

      .demo-controls {
        display: flex;
        align-items: center;
        gap: 12px;
      }

      .demo-controls .btn {
        padding: 10px 20px;
        border: 1px solid transparent;
        border-radius: 8px;
        font-size: 14px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.2s ease;
        text-decoration: none;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        min-width: 120px;
        justify-content: center;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
      }

      .btn--primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-color: transparent;
      }

      .btn--primary:hover:not(:disabled) {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.4);
      }

      .btn--secondary {
        background: rgba(30, 40, 60, 0.8);
        color: #b0b8c8;
        border-color: rgba(255, 255, 255, 0.1);
      }

      .btn--secondary:hover:not(:disabled) {
        background: rgba(40, 50, 75, 0.9);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
      }

      .btn:disabled {
        opacity: 0.6;
        cursor: not-allowed;
        transform: none !important;
        box-shadow: none !important;
      }

      .btn-sm { 
        padding: 6px 12px; 
        font-size: 12px;
        min-width: 80px;
      }

      .zone-select {
        padding: 10px 14px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        background: rgba(30, 40, 60, 0.8);
        color: #b0b8c8;
        font-size: 14px;
        cursor: pointer;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        transition: all 0.2s ease;
      }

      .zone-select:focus {
        outline: none;
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
      }

      .demo-content {
        display: flex;
        flex: 1;
        gap: 24px;
        padding: 24px;
        background: #0a0f1a;
      }

      .demo-main {
        flex: 2;
        min-height: 500px;
        background: #111827;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.06);
      }

      .pose-detection-container {
        height: 100%;
        position: relative;
      }

      .demo-sidebar {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 20px;
        max-width: 300px;
      }

      .metrics-panel, .health-panel, .debug-panel {
        background: rgba(17, 24, 39, 0.9);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 15px;
      }

      .metrics-panel h4, .health-panel h4, .debug-panel h4 {
        margin: 0 0 15px 0;
        color: #e0e0e0;
        font-size: 14px;
        font-weight: 600;
      }

      .metric, .health-check {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        font-size: 13px;
      }

      .metric label, .health-check label {
        color: #8899aa;
      }

      .metric span, .health-check span {
        font-weight: 500;
        color: #c8d0dc;
      }

      .debug-actions {
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        margin-bottom: 10px;
      }

      .debug-info textarea {
        width: 100%;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 4px;
        padding: 8px;
        font-family: monospace;
        font-size: 11px;
        resize: vertical;
        background: #0a0f1a;
        color: #c8d0dc;
      }

      .error-display {
        background: rgba(220, 53, 69, 0.15);
        color: #f5a0a8;
        border: 1px solid rgba(220, 53, 69, 0.3);
        border-radius: 4px;
        padding: 12px;
        margin: 10px 20px;
      }

      .health-unknown { color: #6c757d; }
      .health-good { color: #28a745; }
      .health-poor { color: #ffc107; }
      .health-bad { color: #dc3545; }

      /* 포즈 추정 모드 표시기 */
      .pose-source-panel {
        background: rgba(17, 24, 39, 0.9);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 15px;
      }

      .pose-source-panel h4 {
        margin: 0 0 12px 0;
        color: #e0e0e0;
        font-size: 14px;
        font-weight: 600;
      }

      .pose-source-indicator {
        display: flex;
        flex-direction: column;
        gap: 8px;
      }

      .pose-source-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        width: fit-content;
      }

      .pose-source-unknown {
        background: rgba(108, 117, 125, 0.15);
        color: #8899aa;
        border: 1px solid rgba(108, 117, 125, 0.3);
      }

      .pose-source-signal {
        background: rgba(0, 204, 136, 0.12);
        color: #00cc88;
        border: 1px solid rgba(0, 204, 136, 0.3);
      }

      .pose-source-model {
        background: rgba(102, 126, 234, 0.12);
        color: #8ea4f0;
        border: 1px solid rgba(102, 126, 234, 0.3);
      }

      .pose-source-description {
        margin: 0;
        font-size: 11px;
        color: #8899aa;
        line-height: 1.4;
      }

      .setup-guide-panel {
        background: rgba(17, 24, 39, 0.9);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 15px;
      }

      .setup-guide-panel h4 {
        margin: 0 0 12px 0;
        color: #e0e0e0;
        font-size: 14px;
        font-weight: 600;
      }

      .setup-levels {
        display: flex;
        flex-direction: column;
        gap: 10px;
      }

      .setup-level {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px;
        border-radius: 6px;
        background: rgba(30, 40, 60, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.06);
      }

      .setup-level-icon {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 11px;
        font-weight: 700;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
      }

      .setup-level-info strong {
        font-size: 12px;
        color: #c8d0dc;
        display: block;
      }

      .setup-level-info p {
        margin: 2px 0 0;
        font-size: 11px;
        color: #8899aa;
      }

      .setup-note {
        margin: 10px 0 0;
        font-size: 11px;
        color: #6b7a8d;
        line-height: 1.5;
      }

      .setup-note code {
        background: rgba(102, 126, 234, 0.12);
        color: #8ea4f0;
        padding: 1px 4px;
        border-radius: 3px;
        font-size: 10px;
      }

      /* 모델 제어 패널 */
      .model-control-panel,
      .split-view-panel,
      .training-quick-panel {
        background: rgba(17, 24, 39, 0.9);
        border: 1px solid rgba(56, 68, 89, 0.6);
        border-radius: 12px;
        padding: 16px;
      }

      .model-control-panel h4,
      .training-quick-panel h4 {
        margin: 0 0 12px 0;
        color: #e0e0e0;
        font-size: 14px;
        font-weight: 600;
      }

      .setting-row-ld {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        gap: 8px;
      }

      .ld-label {
        color: #8899aa;
        font-size: 11px;
        flex-shrink: 0;
      }

      .ld-select {
        flex: 1;
        padding: 6px 10px;
        border: 1px solid rgba(56, 68, 89, 0.6);
        border-radius: 6px;
        background: rgba(15, 20, 35, 0.8);
        color: #b0b8c8;
        font-size: 12px;
        cursor: pointer;
        min-width: 0;
      }

      .ld-select:focus {
        outline: none;
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.15);
      }

      .ld-select option {
        background: #1a2234;
        color: #c8d0dc;
      }

      .model-info-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        padding: 6px 8px;
        background: rgba(30, 40, 60, 0.6);
        border-radius: 6px;
      }

      .model-pck-badge {
        font-size: 11px;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 8px;
        background: rgba(102, 126, 234, 0.15);
        color: #8ea4f0;
      }

      .model-actions,
      .training-actions {
        display: flex;
        gap: 8px;
        margin-top: 10px;
      }

      .btn-ld {
        flex: 1;
        padding: 7px 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        font-size: 12px;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.2s ease;
        text-align: center;
      }

      .btn-ld:disabled {
        opacity: 0.4;
        cursor: not-allowed;
      }

      .btn-ld-accent {
        background: rgba(102, 126, 234, 0.15);
        color: #8ea4f0;
        border-color: rgba(102, 126, 234, 0.3);
      }

      .btn-ld-accent:hover:not(:disabled) {
        background: rgba(102, 126, 234, 0.25);
        border-color: rgba(102, 126, 234, 0.5);
      }

      .btn-ld-muted {
        background: rgba(30, 40, 60, 0.8);
        color: #8899aa;
        border-color: rgba(255, 255, 255, 0.08);
      }

      .btn-ld-muted:hover:not(:disabled) {
        background: rgba(40, 50, 70, 0.9);
        color: #b0b8c8;
      }

      .btn-ld-toggle {
        min-width: 44px;
        flex: 0;
        padding: 4px 10px;
        background: rgba(30, 40, 60, 0.8);
        color: #8899aa;
        border-color: rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        font-size: 11px;
      }

      .btn-ld-toggle.active {
        background: rgba(0, 212, 255, 0.15);
        color: #00d4ff;
        border-color: rgba(0, 212, 255, 0.4);
      }

      .model-status-text {
        margin-top: 8px;
        font-size: 11px;
        color: #6b7a8d;
      }

      .training-status-row {
        margin-bottom: 8px;
      }

      .training-status-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 10px;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        background: rgba(108, 117, 125, 0.15);
        color: #8899aa;
        border: 1px solid rgba(108, 117, 125, 0.3);
      }

      .training-status-badge.training {
        background: rgba(251, 191, 36, 0.12);
        color: #fbbf24;
        border-color: rgba(251, 191, 36, 0.3);
      }

      .training-status-badge.recording {
        background: rgba(239, 68, 68, 0.12);
        color: #ef4444;
        border-color: rgba(239, 68, 68, 0.3);
        animation: pulse 1.5s ease-in-out infinite;
      }

      /* A/B 분할 뷰 오버레이 */
      .split-view-divider {
        position: absolute;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 2px;
        background: repeating-linear-gradient(
          to bottom,
          rgba(255, 255, 255, 0.4) 0px,
          rgba(255, 255, 255, 0.4) 6px,
          transparent 6px,
          transparent 12px
        );
        z-index: 15;
        pointer-events: none;
      }

      .split-view-label {
        position: absolute;
        top: 8px;
        z-index: 16;
        font-size: 10px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        padding: 3px 8px;
        border-radius: 4px;
        pointer-events: none;
      }

      .split-view-label.left {
        left: 8px;
        background: rgba(0, 204, 136, 0.2);
        color: #00cc88;
      }

      .split-view-label.right {
        right: 8px;
        background: rgba(102, 126, 234, 0.2);
        color: #8ea4f0;
      }

      /* 훈련 패널 모달 오버레이 */
      .training-panel-overlay {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: rgba(0, 0, 0, 0.7);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 1000;
      }

      .training-panel-modal {
        background: #0d1117;
        border: 1px solid rgba(56, 68, 89, 0.6);
        border-radius: 12px;
        padding: 24px;
        min-width: 400px;
        max-width: 600px;
        max-height: 80vh;
        overflow-y: auto;
        color: #e0e0e0;
      }

      .training-panel-modal h3 {
        margin: 0 0 16px 0;
        font-size: 18px;
        color: #e0e0e0;
      }

      .training-panel-modal .close-btn {
        float: right;
        background: rgba(30, 40, 60, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #8899aa;
        border-radius: 6px;
        padding: 4px 10px;
        cursor: pointer;
        font-size: 12px;
      }

      .training-panel-modal .close-btn:hover {
        background: rgba(50, 60, 80, 0.9);
        color: #c8d0dc;
      }
    `;
    
    if (!document.querySelector('#live-demo-enhanced-styles')) {
      style.id = 'live-demo-enhanced-styles';
      document.head.appendChild(style);
    }
  }

  initializePoseCanvas() {
    try {
      this.components.poseCanvas = new PoseDetectionCanvas('pose-detection-main', {
        width: 800,
        height: 600,
        autoResize: true,
        enableStats: true,
        enableControls: false, // 부모에서 컨트롤을 처리함
        zoneId: this.state.currentZone
      });

      // 캔버스 콜백 설정
      this.components.poseCanvas.setCallback('onStateChange', (state) => {
        this.handleCanvasStateChange(state);
      });

      this.components.poseCanvas.setCallback('onPoseUpdate', (data) => {
        this.handlePoseUpdate(data);
      });

      this.components.poseCanvas.setCallback('onError', (error) => {
        this.handleCanvasError(error);
      });

      this.components.poseCanvas.setCallback('onConnectionChange', (state) => {
        this.handleConnectionStateChange(state);
      });

      this.logger.info('포즈 감지 캔버스 초기화됨');
    } catch (error) {
      this.logger.error('포즈 캔버스 초기화 실패', { error: error.message });
      throw error;
    }
  }

  setupEnhancedControls() {
    // 메인 컨트롤
    const startBtn = this.container.querySelector('#start-enhanced-demo');
    const stopBtn = this.container.querySelector('#stop-enhanced-demo');
    const debugBtn = this.container.querySelector('#toggle-debug');
    const zoneSelector = this.container.querySelector('#zone-selector');

    if (startBtn) {
      startBtn.addEventListener('click', () => this.startDemo());
    }

    if (stopBtn) {
      stopBtn.addEventListener('click', () => this.stopDemo());
    }

    // 오프라인 데모 버튼 — 서버 없이 클라이언트 사이드 애니메이션 실행
    const offlineDemoBtn = this.container.querySelector('#run-offline-demo');
    if (offlineDemoBtn) {
      offlineDemoBtn.addEventListener('click', () => {
        if (this.components.poseCanvas) {
          this.components.poseCanvas.toggleDemo();
        }
      });
    }

    if (debugBtn) {
      debugBtn.addEventListener('click', () => this.toggleDebugMode());
    }

    if (zoneSelector) {
      zoneSelector.addEventListener('change', (e) => this.changeZone(e.target.value));
      zoneSelector.value = this.state.currentZone;
    }

    // 디버그 컨트롤
    const forceReconnectBtn = this.container.querySelector('#force-reconnect');
    const clearErrorsBtn = this.container.querySelector('#clear-errors');
    const exportLogsBtn = this.container.querySelector('#export-logs');

    if (forceReconnectBtn) {
      forceReconnectBtn.addEventListener('click', () => this.forceReconnect());
    }

    if (clearErrorsBtn) {
      clearErrorsBtn.addEventListener('click', () => this.clearErrors());
    }

    if (exportLogsBtn) {
      exportLogsBtn.addEventListener('click', () => this.exportLogs());
    }

    // 모델, 훈련 및 분할 뷰 컨트롤 설정
    this.setupModelTrainingControls();

    this.logger.debug('향상된 컨트롤 설정 완료');
  }

  setupMonitoring() {
    // 주기적 헬스 체크 설정
    if (this.config.enablePerformanceMonitoring) {
      this.healthCheckInterval = setInterval(() => {
        this.performHealthCheck();
      }, this.config.healthCheckInterval);
    }

    // 주기적 UI 업데이트 설정
    this.uiUpdateInterval = setInterval(() => {
      this.updateMetricsDisplay();
    }, 1000);

    // 데이터 소스 변경을 위해 센싱 서비스 구독
    this._sensingStateUnsub = sensingService.onStateChange(() => {
      this.updateSourceBanner();
      this.updateStatusIndicator();
    });
    // 데이터 기반 배너 업데이트 속도 제한 (프레임은 10Hz로 수신됨)
    let lastBannerUpdate = 0;
    this._sensingDataUnsub = sensingService.onData(() => {
      const now = Date.now();
      if (now - lastBannerUpdate > 2000) {
        lastBannerUpdate = now;
        this.updateSourceBanner();
      }
    });
    // 초기 배너 업데이트
    this.updateSourceBanner();

    this.logger.debug('모니터링 설정 완료');
  }

  // 캔버스 콜백을 위한 이벤트 핸들러
  handleCanvasStateChange(state) {
    this.state.isActive = state.isActive;
    this.updateUI();
    this.logger.debug('캔버스 상태 변경됨', { state });
  }

  handlePoseUpdate(data) {
    this.metrics.frameCount++;
    this.metrics.lastUpdate = Date.now();
    // 백엔드에서 제공하는 경우 포즈 소스 표시기 업데이트
    if (data.pose_source && data.pose_source !== this.state.poseSource) {
      this.setState({ poseSource: data.pose_source });
    }
    this.updateDebugOutput(`포즈 업데이트: ${data.persons?.length || 0}명 감지됨 (${data.pose_source || '알 수 없음'})`);
  }

  handleCanvasError(error) {
    this.metrics.errorCount++;
    this.logger.error('캔버스 에러', { error: error.message });
    this.showError(`캔버스 에러: ${error.message}`);
  }

  handleConnectionStateChange(state) {
    this.state.connectionState = state;
    this.updateUI();
    this.logger.debug('연결 상태 변경됨', { state });
  }

  // 데모 시작
  async startDemo() {
    if (this.state.isActive) {
      this.logger.warn('데모가 이미 활성 상태입니다');
      return;
    }
    
    try {
      this.logger.info('향상된 데모 시작 중');
      this.metrics.startTime = Date.now();
      this.metrics.frameCount = 0;
      this.metrics.errorCount = 0;
      this.metrics.connectionAttempts++;
      
      // UI 상태 업데이트
      this.setState({ isActive: true, connectionState: 'connecting' });
      this.clearError();
      
      // 포즈 감지 캔버스 시작
      await this.components.poseCanvas.start();
      
      this.logger.info('향상된 데모가 성공적으로 시작되었습니다');
      this.updateDebugOutput('데모가 성공적으로 시작되었습니다');
      
    } catch (error) {
      this.logger.error('향상된 데모 시작 실패', { error: error.message });
      this.showError(`시작 실패: ${error.message}`);
      this.setState({ isActive: false, connectionState: 'error' });
    }
  }

  // 데모 중단
  stopDemo() {
    if (!this.state.isActive) {
      this.logger.warn('데모가 활성 상태가 아닙니다');
      return;
    }
    
    try {
      this.logger.info('향상된 데모 중단 중');
      
      // 포즈 감지 캔버스 중단
      this.components.poseCanvas.stop();
      
      // 상태 업데이트
      this.setState({ isActive: false, connectionState: 'disconnected' });
      this.clearError();
      
      this.logger.info('향상된 데모가 성공적으로 중단되었습니다');
      this.updateDebugOutput('데모가 성공적으로 중단되었습니다');
      
    } catch (error) {
      this.logger.error('향상된 데모 중단 중 오류 발생', { error: error.message });
      this.showError(`중단 중 오류 발생: ${error.message}`);
    }
  }

  // 향상된 제어 메서드들
  toggleDebugMode() {
    this.state.debugMode = !this.state.debugMode;
    const debugPanel = this.container.querySelector('#debug-panel');
    const debugBtn = this.container.querySelector('#toggle-debug');
    
    if (debugPanel) {
      debugPanel.style.display = this.state.debugMode ? 'block' : 'none';
    }
    
    if (debugBtn) {
      debugBtn.textContent = this.state.debugMode ? '디버그 숨기기' : '디버그 모드';
      debugBtn.classList.toggle('active', this.state.debugMode);
    }
    
    this.logger.info('디버그 모드 전환됨', { enabled: this.state.debugMode });
  }

  async changeZone(zoneId) {
    this.logger.info('구역 변경 중', { from: this.state.currentZone, to: zoneId });
    this.state.currentZone = zoneId;
    
    // 캔버스 설정 업데이트
    if (this.components.poseCanvas) {
      this.components.poseCanvas.updateConfig({ zoneId });
      
      // 현재 활성 상태라면 재연결
      if (this.state.isActive) {
        await this.components.poseCanvas.reconnect();
      }
    }
  }

  async forceReconnect() {
    if (!this.state.isActive) {
      this.showError('재연결 불가 - 데모가 활성 상태가 아닙니다');
      return;
    }
    
    try {
      this.logger.info('강제 재연결 시도 중');
      await this.components.poseCanvas.reconnect();
      this.updateDebugOutput('강제 재연결이 시작되었습니다');
    } catch (error) {
      this.logger.error('강제 재연결 실패', { error: error.message });
      this.showError(`재연결 실패: ${error.message}`);
    }
  }

  clearErrors() {
    this.metrics.errorCount = 0;
    this.clearError();
    poseService.clearValidationErrors();
    this.updateDebugOutput('에러 초기화됨');
    this.logger.info('에러 초기화됨');
  }

  exportLogs() {
    const logs = {
      timestamp: new Date().toISOString(),
      state: this.state,
      metrics: this.metrics,
      poseServiceMetrics: poseService.getPerformanceMetrics(),
      wsServiceStats: wsService.getAllConnectionStats(),
      canvasStats: this.components.poseCanvas?.getPerformanceMetrics()
    };
    
    const blob = new Blob([JSON.stringify(logs, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pose-detection-logs-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    
    this.updateDebugOutput('로그 내보내기 완료');
    this.logger.info('로그 내보내기 완료');
  }

  // 상태 관리
  setState(newState) {
    this.state = { ...this.state, ...newState };
    this.updateUI();
  }

  updateUI() {
    this.updateStatusIndicator();
    this.updateControls();
    this.updateMetricsDisplay();
    this.updatePoseSourceIndicator();
  }

  updateStatusIndicator() {
    const indicator = this.container.querySelector('#demo-status-indicator');
    const text = this.container.querySelector('#demo-status-text');
    
    if (indicator) {
      indicator.className = `status-indicator ${this.getStatusClass()}`;
    }
    
    if (text) {
      text.textContent = this.getStatusText();
    }
  }

  getStatusClass() {
    if (!this.state.isActive) {
      return this.state.connectionState === 'error' ? 'error' : '';
    }
    const ds = sensingService.dataSource;
    if (ds === 'live') return 'active';
    if (ds === 'server-simulated') return 'sim';
    return 'connecting';
  }

  getStatusText() {
    if (!this.state.isActive) {
      return this.state.connectionState === 'error' ? '에러' : '준비 완료';
    }
    const ds = sensingService.dataSource;
    if (ds === 'live') return '활성 \u2014 ESP32 라이브';
    if (ds === 'server-simulated') return '활성 \u2014 시뮬레이션 데이터';
    if (ds === 'simulated') return '활성 \u2014 오프라인 시뮬레이션';
    return '연결 중...';
  }

  /** 라이브 데모 상단의 주요 데이터 소스 배너를 업데이트합니다. */
  updateSourceBanner() {
    const banner = this.container.querySelector('#demo-source-banner');
    if (!banner) return;
    const ds = sensingService.dataSource;
    const config = {
      'live':             { text: '라이브 \u2014 ESP32 하드웨어 연결됨',           cls: 'demo-source-live' },
      'server-simulated': { text: '시뮬레이션 데이터 \u2014 하드웨어 감지되지 않음', cls: 'demo-source-sim' },
      'reconnecting':     { text: '서버 재연결 중...',                      cls: 'demo-source-reconnecting' },
      'simulated':        { text: '오프라인 \u2014 서버 연결 불가, 로컬 시뮬레이션', cls: 'demo-source-offline' },
    };
    const cfg = config[ds] || config['reconnecting'];
    banner.textContent = cfg.text;
    banner.className = 'demo-source-banner ' + cfg.cls;
  }

  updateControls() {
    const startBtn = this.container.querySelector('#start-enhanced-demo');
    const stopBtn = this.container.querySelector('#stop-enhanced-demo');
    const zoneSelector = this.container.querySelector('#zone-selector');
    
    if (startBtn) {
      startBtn.disabled = this.state.isActive;
    }
    
    if (stopBtn) {
      stopBtn.disabled = !this.state.isActive;
    }
    
    if (zoneSelector) {
      zoneSelector.disabled = this.state.isActive;
    }
  }

  updateMetricsDisplay() {
    const elements = {
      connectionStatus: this.container.querySelector('#connection-status'),
      frameCount: this.container.querySelector('#frame-count'),
      uptime: this.container.querySelector('#uptime'),
      errorCount: this.container.querySelector('#error-count'),
      lastUpdate: this.container.querySelector('#last-update')
    };

    if (elements.connectionStatus) {
      const ds = sensingService.dataSource;
      const dsLabels = {
        'live':              '연결됨 \u2014 ESP32',
        'server-simulated':  '연결됨 \u2014 시뮬레이션',
        'reconnecting':      '재연결 중...',
        'simulated':         '오프라인 \u2014 시뮬레이션',
      };
      const label = dsLabels[ds] || this.state.connectionState;
      elements.connectionStatus.textContent = label;
      const cls = ds === 'live' ? 'good'
        : ds === 'server-simulated' ? 'sim'
        : ds === 'simulated' ? 'bad'
        : this.getHealthClass(this.state.connectionState);
      elements.connectionStatus.className = `health-${cls}`;
    }

    if (elements.frameCount) {
      elements.frameCount.textContent = this.metrics.frameCount;
    }

    if (elements.uptime) {
      const uptime = this.metrics.startTime ? 
        Math.round((Date.now() - this.metrics.startTime) / 1000) : 0;
      elements.uptime.textContent = `${uptime}s`;
    }

    if (elements.errorCount) {
      elements.errorCount.textContent = this.metrics.errorCount;
      elements.errorCount.className = this.metrics.errorCount > 0 ? 'health-bad' : 'health-good';
    }

    if (elements.lastUpdate) {
      const lastUpdate = this.metrics.lastUpdate ? 
        new Date(this.metrics.lastUpdate).toLocaleTimeString() : '없음';
      elements.lastUpdate.textContent = lastUpdate;
    }
  }

  updatePoseSourceIndicator() {
    const badge = this.container.querySelector('#pose-source-badge');
    const description = this.container.querySelector('#pose-source-description');

    if (!badge || !description) return;

    const source = this.state.poseSource;

    if (source === 'model_inference') {
      badge.className = 'pose-source-badge pose-source-model';
      badge.textContent = '모델 추론';
      description.textContent =
        'RVF 컨테이너에서 로드된 학습된 신경망에 의해 ' +
        '포즈가 추정됩니다.';
    } else if (source === 'signal_derived') {
      badge.className = 'pose-source-badge pose-source-signal';
      badge.textContent = '신호 기반';
      description.textContent =
        '실시간 CSI 신호 특징(움직임 전력, 호흡률, 분산)으로부터 ' +
        '키포인트를 직접 도출합니다.';
    } else {
      badge.className = 'pose-source-badge pose-source-unknown';
      badge.textContent = '알 수 없음';
      description.textContent = '첫 프레임 대기 중...';
    }
  }

  getHealthClass(status) {
    switch (status) {
      case 'connected': return 'good';
      case 'connecting': return 'poor';
      case 'error': return 'bad';
      default: return 'unknown';
    }
  }

  async performHealthCheck() {
    try {
      // 포즈 서비스 헬스 체크
      const poseHealth = await poseService.healthCheck();
      this.updateHealthDisplay('pose-service-health', poseHealth.healthy);

      // WebSocket 헬스 체크
      const wsStats = wsService.getAllConnectionStats();
      const wsHealthy = wsStats.connections.some(conn => conn.status === 'connected');
      this.updateHealthDisplay('websocket-health', wsHealthy);

      // API 헬스 체크 (간소화됨)
      this.updateHealthDisplay('api-health', poseHealth.apiHealthy);

    } catch (error) {
      this.logger.error('헬스 체크 실패', { error: error.message });
    }
  }

  updateHealthDisplay(elementId, isHealthy) {
    const element = this.container.querySelector(`#${elementId}`);
    if (element) {
      element.textContent = isHealthy ? '양호' : '불량';
      element.className = isHealthy ? 'health-good' : 'health-poor';
    }
  }

  updateDebugOutput(message) {
    if (!this.state.debugMode) return;
    
    const debugOutput = this.container.querySelector('#debug-output');
    if (debugOutput) {
      const timestamp = new Date().toLocaleTimeString();
      const newLine = `[${timestamp}] ${message}\n`;
      debugOutput.value = (debugOutput.value + newLine).split('\n').slice(-50).join('\n');
      debugOutput.scrollTop = debugOutput.scrollHeight;
    }
  }

  showError(message) {
    const errorDisplay = this.container.querySelector('#error-display');
    if (errorDisplay) {
      errorDisplay.textContent = message;
      errorDisplay.style.display = 'block';
    }
    
    // 10초 후 자동 숨김
    setTimeout(() => this.clearError(), 10000);
  }

  clearError() {
    const errorDisplay = this.container.querySelector('#error-display');
    if (errorDisplay) {
      errorDisplay.style.display = 'none';
    }
  }

  // --- 모델 제어 메서드들 ---

  async fetchModels() {
    if (!modelService) return;
    try {
      const data = await modelService.listModels();
      this.modelState.models = data?.models || [];
      this.populateModelSelector();
      // 모델이 이미 활성화되어 있는지 확인
      const active = await modelService.getActiveModel();
      if (active && active.model_id) {
        this.modelState.activeModelId = active.model_id;
        this.modelState.activeModelInfo = active;
        this.updateModelUI();
      }
    } catch (error) {
      this.logger.warn('모델 목록을 가져올 수 없습니다', { error: error.message });
    }
  }

  populateModelSelector() {
    const selector = this.container.querySelector('#model-selector');
    if (!selector) return;
    // 첫 번째 "신호 기반 추정" 옵션 유지
    selector.innerHTML = '<option value="">신호 기반 추정 (모델 없음)</option>';
    this.modelState.models.forEach(model => {
      const opt = document.createElement('option');
      opt.value = model.id || model.model_id || model.name;
      opt.textContent = model.name || model.id || '알 수 없는 모델';
      selector.appendChild(opt);
    });
    if (this.modelState.activeModelId) {
      selector.value = this.modelState.activeModelId;
    }
  }

  async handleLoadModel() {
    if (!modelService) return;
    const selector = this.container.querySelector('#model-selector');
    const modelId = selector?.value;
    if (!modelId) {
      this.setModelStatus('모델을 먼저 선택하세요');
      return;
    }
    try {
      this.modelState.loading = true;
      this.setModelStatus('로딩 중...');
      const loadBtn = this.container.querySelector('#load-model-btn');
      if (loadBtn) loadBtn.disabled = true;

      await modelService.loadModel(modelId);
      this.modelState.activeModelId = modelId;

      // 상세 정보 조회 시도
      try {
        const info = await modelService.getModel(modelId);
        this.modelState.activeModelInfo = info;
      } catch (e) {
        this.modelState.activeModelInfo = { model_id: modelId };
      }

      // LoRA 프로필 조회
      try {
        const profiles = await modelService.getLoraProfiles();
        this.modelState.loraProfiles = profiles || [];
      } catch (e) {
        this.modelState.loraProfiles = [];
      }

      this.modelState.loading = false;
      this.updateModelUI();
      this.updateSplitViewAvailability();

      // 포즈 소스 배지를 모델 추론으로 업데이트
      this.setState({ poseSource: 'model_inference' });

    } catch (error) {
      this.modelState.loading = false;
      this.setModelStatus(`에러: ${error.message}`);
      const loadBtn = this.container.querySelector('#load-model-btn');
      if (loadBtn) loadBtn.disabled = false;
      this.logger.error('모델 로드 실패', { error: error.message });
    }
  }

  async handleUnloadModel() {
    if (!modelService) return;
    try {
      await modelService.unloadModel();
      this.modelState.activeModelId = null;
      this.modelState.activeModelInfo = null;
      this.modelState.loraProfiles = [];
      this.modelState.selectedLoraProfile = null;
      this.updateModelUI();
      this.updateSplitViewAvailability();
      this.disableSplitView();
      this.setState({ poseSource: 'signal_derived' });
    } catch (error) {
      this.setModelStatus(`에러: ${error.message}`);
      this.logger.error('모델 언로드 실패', { error: error.message });
    }
  }

  async handleLoraProfileChange(profileName) {
    if (!modelService || !this.modelState.activeModelId) return;
    if (!profileName) return;
    try {
      await modelService.activateLoraProfile(this.modelState.activeModelId, profileName);
      this.modelState.selectedLoraProfile = profileName;
      this.setModelStatus(`LoRA: ${profileName} 활성화됨`);
    } catch (error) {
      this.setModelStatus(`LoRA 에러: ${error.message}`);
    }
  }

  updateModelUI() {
    const loadBtn = this.container.querySelector('#load-model-btn');
    const unloadBtn = this.container.querySelector('#unload-model-btn');
    const infoRow = this.container.querySelector('#model-active-info');
    const nameEl = this.container.querySelector('#model-active-name');
    const pckEl = this.container.querySelector('#model-active-pck');
    const loraRow = this.container.querySelector('#lora-profile-row');
    const loraSel = this.container.querySelector('#lora-profile-selector');

    const isLoaded = !!this.modelState.activeModelId;

    if (loadBtn) loadBtn.disabled = isLoaded;
    if (unloadBtn) unloadBtn.disabled = !isLoaded;

    if (infoRow) {
      infoRow.style.display = isLoaded ? 'flex' : 'none';
    }

    if (isLoaded && this.modelState.activeModelInfo) {
      const info = this.modelState.activeModelInfo;
      const name = info.name || info.model_id || this.modelState.activeModelId;
      const version = info.version ? ` v${info.version}` : '';
      const pck = info.pck_score != null ? info.pck_score.toFixed(2) : '--';
      if (nameEl) nameEl.textContent = `${name}${version}`;
      if (pckEl) pckEl.textContent = `PCK: ${pck}`;
      this.setModelStatus(`모델: ${name} (PCK: ${pck})`);
    } else if (!isLoaded) {
      this.setModelStatus('로드된 모델 없음');
    }

    // LoRA 프로필
    if (loraRow && loraSel) {
      if (isLoaded && this.modelState.loraProfiles.length > 0) {
        loraRow.style.display = 'flex';
        loraSel.innerHTML = '<option value="">없음</option>';
        this.modelState.loraProfiles.forEach(profile => {
          const opt = document.createElement('option');
          opt.value = profile.name || profile;
          opt.textContent = profile.name || profile;
          loraSel.appendChild(opt);
        });
      } else {
        loraRow.style.display = 'none';
      }
    }
  }

  setModelStatus(text) {
    const el = this.container.querySelector('#model-status-text');
    if (el) el.textContent = text;
  }

  // --- A/B 분할 뷰 메서드들 ---

  updateSplitViewAvailability() {
    const toggle = this.container.querySelector('#split-view-toggle');
    if (toggle) {
      toggle.disabled = !this.modelState.activeModelId;
    }
  }

  toggleSplitView() {
    if (!this.modelState.activeModelId) return;
    this.splitViewActive = !this.splitViewActive;
    const toggle = this.container.querySelector('#split-view-toggle');
    if (toggle) {
      toggle.textContent = this.splitViewActive ? '켜짐' : '꺼짐';
      toggle.classList.toggle('active', this.splitViewActive);
    }
    this.updateSplitViewOverlay();
  }

  disableSplitView() {
    this.splitViewActive = false;
    const toggle = this.container.querySelector('#split-view-toggle');
    if (toggle) {
      toggle.textContent = '꺼짐';
      toggle.classList.remove('active');
    }
    this.updateSplitViewOverlay();
  }

  updateSplitViewOverlay() {
    const mainContainer = this.container.querySelector('.pose-detection-container');
    if (!mainContainer) return;

    // 기존 오버레이 제거
    mainContainer.querySelectorAll('.split-view-divider, .split-view-label').forEach(el => el.remove());

    if (this.splitViewActive) {
      const divider = document.createElement('div');
      divider.className = 'split-view-divider';
      mainContainer.appendChild(divider);

      const leftLabel = document.createElement('div');
      leftLabel.className = 'split-view-label left';
      leftLabel.textContent = '신호 기반';
      mainContainer.appendChild(leftLabel);

      const rightLabel = document.createElement('div');
      rightLabel.className = 'split-view-label right';
      rightLabel.textContent = '모델 추론';
      mainContainer.appendChild(rightLabel);
    }
  }

  // --- 훈련 퀵 패널 메서드들 ---

  updateTrainingStatus() {
    const badge = this.container.querySelector('#training-status-badge');
    if (!badge) return;

    const state = this.trainingState.status;
    badge.classList.remove('training', 'recording');

    if (state === 'training') {
      badge.classList.add('training');
      badge.textContent = `훈련 에폭 ${this.trainingState.epoch}/${this.trainingState.totalEpochs}`;
    } else if (state === 'recording') {
      badge.classList.add('recording');
      badge.textContent = '녹화 중...';
    } else {
      badge.textContent = '대기 중';
    }
  }

  async handleQuickRecord() {
    if (!trainingService) {
      this.logger.warn('훈련 서비스 사용 불가');
      return;
    }
    try {
      await trainingService.startRecording({ session_name: `quick_${Date.now()}`, duration_secs: 60 });
      this.trainingState.status = 'recording';
      this.updateTrainingStatus();
      // 약 65초 후 자동 리셋
      setTimeout(() => {
        if (this.trainingState.status === 'recording') {
          this.trainingState.status = 'idle';
          this.updateTrainingStatus();
        }
      }, 65000);
    } catch (error) {
      this.logger.error('퀵 녹화 실패', { error: error.message });
    }
  }

  showTrainingPanel() {
    // 훈련 패널을 위한 간단한 모달 오버레이 생성
    const existing = document.querySelector('.training-panel-overlay');
    if (existing) existing.remove();

    const overlay = document.createElement('div');
    overlay.className = 'training-panel-overlay';
    overlay.innerHTML = `
      <div class="training-panel-modal">
        <button class="close-btn" id="close-training-modal">닫기</button>
        <h3>훈련 패널</h3>
        <p style="color: #8899aa; font-size: 13px; margin-bottom: 16px;">
          여기에서 모델 훈련을 구성하고 시작할 수 있습니다. 백엔드 훈련 API에 연결하여 에폭, 데이터셋 및 체크포인트를 관리하세요.
        </p>
        <div style="display: flex; flex-direction: column; gap: 10px;">
          <div class="setting-row-ld">
            <label class="ld-label" style="flex: 1;">상태:</label>
            <span style="color: #c8d0dc; font-size: 12px;">${this.trainingState.status}</span>
          </div>
          <div class="setting-row-ld">
            <label class="ld-label" style="flex: 1;">훈련 서비스:</label>
            <span style="color: ${trainingService ? '#00cc88' : '#ef4444'}; font-size: 12px;">${trainingService ? '연결됨' : '사용 불가'}</span>
          </div>
        </div>
      </div>
    `;

    document.body.appendChild(overlay);

    // 닫기 핸들러
    overlay.querySelector('#close-training-modal').addEventListener('click', () => overlay.remove());
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) overlay.remove();
    });
  }

  // --- 서비스 이벤트 리스너 ---

  setupServiceListeners() {
    if (modelService) {
      const unsub1 = modelService.on('model-loaded', (data) => {
        this.logger.info('모델 로드됨 이벤트', data);
      });
      const unsub2 = modelService.on('model-unloaded', () => {
        this.modelState.activeModelId = null;
        this.modelState.activeModelInfo = null;
        this.updateModelUI();
        this.disableSplitView();
      });
      this.subscriptions.push(unsub1, unsub2);
    }

    if (trainingService) {
      const unsub3 = trainingService.on('progress', (data) => {
        if (data && data.epoch != null) {
          this.trainingState.epoch = data.epoch;
          this.trainingState.totalEpochs = data.total_epochs || data.totalEpochs || this.trainingState.totalEpochs;
          this.trainingState.status = 'training';
          this.updateTrainingStatus();
        }
      });
      const unsub4 = trainingService.on('training-stopped', () => {
        this.trainingState.status = 'idle';
        this.updateTrainingStatus();
      });
      this.subscriptions.push(unsub3, unsub4);
    }
  }

  // --- 향상된 컨트롤 설정 ---

  setupModelTrainingControls() {
    // 모델 제어 버튼
    const loadBtn = this.container.querySelector('#load-model-btn');
    const unloadBtn = this.container.querySelector('#unload-model-btn');
    const loraSel = this.container.querySelector('#lora-profile-selector');
    const splitToggle = this.container.querySelector('#split-view-toggle');
    const openTrainingBtn = this.container.querySelector('#open-training-panel-btn');
    const quickRecordBtn = this.container.querySelector('#quick-record-btn');

    if (loadBtn) loadBtn.addEventListener('click', () => this.handleLoadModel());
    if (unloadBtn) unloadBtn.addEventListener('click', () => this.handleUnloadModel());
    if (loraSel) loraSel.addEventListener('change', (e) => this.handleLoraProfileChange(e.target.value));
    if (splitToggle) splitToggle.addEventListener('click', () => this.toggleSplitView());
    if (openTrainingBtn) openTrainingBtn.addEventListener('click', () => this.showTrainingPanel());
    if (quickRecordBtn) quickRecordBtn.addEventListener('click', () => this.handleQuickRecord());
  }

  // 자원 정리
  dispose() {
    try {
      this.logger.info('LiveDemoTab 컴포넌트 폐기 중');
      
      // 실행 중인 경우 데모 중단
      if (this.state.isActive) {
        this.stopDemo();
      }
      
      // 인터벌 클리어
      if (this.healthCheckInterval) {
        clearInterval(this.healthCheckInterval);
      }
      
      if (this.uiUpdateInterval) {
        clearInterval(this.uiUpdateInterval);
      }
      
      // 캔버스 컴포넌트 폐기
      if (this.components.poseCanvas) {
        this.components.poseCanvas.dispose();
      }
      
      // 서비스 구독 해제
      this.subscriptions.forEach(unsubscribe => unsubscribe());
      this.subscriptions = [];
      if (this._sensingStateUnsub) this._sensingStateUnsub();
      if (this._sensingDataUnsub) this._sensingDataUnsub();
      if (this._autoStartUnsub) this._autoStartUnsub();
      
      this.logger.info('LiveDemoTab 컴포넌트가 성공적으로 폐기되었습니다');
    } catch (error) {
      this.logger.error('폐기 중 오류 발생', { error: error.message });
    }
  }
}
