// WiFi DensePose 애플리케이션 - 메인 진입점

import { TabManager } from './components/TabManager.js';
import { DashboardTab } from './components/DashboardTab.js';
import { HardwareTab } from './components/HardwareTab.js';
import { LiveDemoTab } from './components/LiveDemoTab.js';
import { SensingTab } from './components/SensingTab.js';
import { apiService } from './services/api.service.js';
import { wsService } from './services/websocket.service.js';
import { healthService } from './services/health.service.js';
import { sensingService } from './services/sensing.service.js';
import { backendDetector } from './utils/backend-detector.js';

class WiFiDensePoseApp {
  constructor() {
    this.components = {};
    this.isInitialized = false;
  }

  // 애플리케이션 초기화
  async init() {
    try {
      console.log('WiFi DensePose UI 초기화 중...');
      
      // 에러 처리 설정
      this.setupErrorHandling();
      
      // 서비스 초기화
      await this.initializeServices();
      
      // UI 컴포넌트 초기화
      this.initializeComponents();
      
      // 전역 이벤트 리스너 설정
      this.setupEventListeners();
      
      this.isInitialized = true;
      console.log('WiFi DensePose UI가 성공적으로 초기화되었습니다');
      
    } catch (error) {
      console.error('애플리케이션 초기화 실패:', error);
      this.showGlobalError('애플리케이션 초기화에 실패했습니다. 페이지를 새로고침해 주세요.');
    }
  }

  // 서비스 초기화
  async initializeServices() {
    // 에러 처리를 위한 응답 인터셉터 추가
    apiService.addResponseInterceptor(async (response, url) => {
      if (!response.ok && response.status === 401) {
        console.warn('인증이 필요함:', url);
        // 필요한 경우 인증 처리 로직 추가
      }
      return response;
    });

    // 백엔드 가용성을 감지하고 그에 따라 초기화
    const useMock = await backendDetector.shouldUseMockServer();
    
    if (useMock) {
      console.log('🧪 테스트를 위해 목(mock) 서버로 초기화 중');
      // 필요한 경우에만 목 서버를 임포트하고 시작
      const { mockServer } = await import('./utils/mock-server.js');
      mockServer.start();
      
      // 사용자에게 알림 표시
      this.showBackendStatus('목 서버 활성화됨 - 테스트 모드', 'warning');
    } else {
      console.log('🔌 백엔드에 연결 중...');

      try {
        const health = await healthService.checkLiveness();
        console.log('✅ 백엔드 응답 확인:', health);
        this.showBackendStatus('Rust 센싱 서버에 연결됨', 'success');
      } catch (error) {
        console.warn('⚠️ 백엔드 사용 불가:', error.message);
        this.showBackendStatus('백엔드 연결 실패 — sensing-server를 실행하세요', 'warning');
      }

      // 대시보드와 라이브 데모 탭에서 즉시 올바른 데이터 소스 상태를 
      // 표시할 수 있도록 센싱 WebSocket 서비스를 조기에 시작합니다.
      sensingService.start();
    }
  }

  // UI 컴포넌트 초기화
  initializeComponents() {
    const container = document.querySelector('.container');
    if (!container) {
      throw new Error('메인 컨테이너를 찾을 수 없습니다');
    }

    // 탭 관리자 초기화
    this.components.tabManager = new TabManager(container);
    this.components.tabManager.init();

    // 탭 컴포넌트 초기화
    this.initializeTabComponents();

    // 탭 변경 처리 설정
    this.components.tabManager.onTabChange((newTab, oldTab) => {
      this.handleTabChange(newTab, oldTab);
    });

  }

  // 개별 탭 컴포넌트 초기화
  initializeTabComponents() {
    // 대시보드 탭
    const dashboardContainer = document.getElementById('dashboard');
    if (dashboardContainer) {
      this.components.dashboard = new DashboardTab(dashboardContainer);
      this.components.dashboard.init().catch(error => {
        console.error('대시보드 초기화 실패:', error);
      });
    }

    // 하드웨어 탭
    const hardwareContainer = document.getElementById('hardware');
    if (hardwareContainer) {
      this.components.hardware = new HardwareTab(hardwareContainer);
      this.components.hardware.init();
    }

    // 라이브 데모 탭
    const demoContainer = document.getElementById('demo');
    if (demoContainer) {
      this.components.demo = new LiveDemoTab(demoContainer);
      this.components.demo.init();
    }

    // 센싱 탭
    const sensingContainer = document.getElementById('sensing');
    if (sensingContainer) {
      this.components.sensing = new SensingTab(sensingContainer);
    }

    // 학습 탭 - 임포트 실패 시 다른 탭에 영향을 주지 않도록 지연 로딩(lazy load) 수행
    this.initTrainingTab();

    // 아키텍처 탭 - 정적 콘텐츠이므로 컴포넌트 불필요

    // 성능 탭 - 정적 콘텐츠이므로 컴포넌트 불필요

    // 애플리케이션 탭 - 정적 콘텐츠이므로 컴포넌트 불필요
  }

  // 학습 탭 패널 지연 로딩 (동적 임포트를 사용하여 실패 시에도 다른 탭 유지)
  async initTrainingTab() {
    try {
      const [{ default: TrainingPanel }, { default: ModelPanel }] = await Promise.all([
        import('./components/TrainingPanel.js'),
        import('./components/ModelPanel.js')
      ]);

      const trainingContainer = document.getElementById('training-panel-container');
      if (trainingContainer) {
        this.components.trainingPanel = new TrainingPanel(trainingContainer);
      }

      const modelContainer = document.getElementById('model-panel-container');
      if (modelContainer) {
        this.components.modelPanel = new ModelPanel(modelContainer);
      }
    } catch (error) {
      console.error('학습 탭 컴포넌트 로드 실패:', error);
    }
  }

  // 탭 변경 처리
  handleTabChange(newTab, oldTab) {
    console.log(`탭 변경: ${oldTab} -> ${newTab}`);
    
    // 데모 탭을 벗어날 때 데모 중단
    if (oldTab === 'demo' && this.components.demo) {
      this.components.demo.stopDemo();
    }
    
    // 활성 탭에 따른 컴포넌트 업데이트
    switch (newTab) {
      case 'dashboard':
        // 대시보드는 보일 때 자동으로 업데이트됨
        break;
        
      case 'hardware':
        // 하드웨어 시각화는 항상 활성 상태임
        break;
        
      case 'demo':
        // 데모는 수동으로 시작됨
        break;

      case 'sensing':
        // 첫 방문 시 센싱 탭 지연 초기화
        if (this.components.sensing && !this.components.sensing.splatRenderer) {
          this.components.sensing.init().catch(error => {
            console.error('센싱 탭 초기화 실패:', error);
          });
        }
        break;

      case 'training':
        // 학습 탭이 보일 때 패널 새로고침
        if (this.components.trainingPanel && typeof this.components.trainingPanel.refresh === 'function') {
          this.components.trainingPanel.refresh();
        }
        if (this.components.modelPanel && typeof this.components.modelPanel.refresh === 'function') {
          this.components.modelPanel.refresh();
        }
        break;
    }
  }

  // 전역 이벤트 리스너 설정
  setupEventListeners() {
    // 윈도우 크기 변경 처리
    window.addEventListener('resize', () => {
      this.handleResize();
    });

    // 가시성 변경 처리 (탭 전환 등)
    document.addEventListener('visibilitychange', () => {
      this.handleVisibilityChange();
    });

    // 페이지 언로드 전 처리
    window.addEventListener('beforeunload', () => {
      this.cleanup();
    });
  }

  // 윈도우 크기 변경 처리
  handleResize() {
    // 필요한 경우 캔버스 크기 업데이트
    const canvases = document.querySelectorAll('canvas');
    canvases.forEach(canvas => {
      const rect = canvas.parentElement.getBoundingClientRect();
      if (canvas.width !== rect.width || canvas.height !== rect.height) {
        canvas.width = rect.width;
        canvas.height = rect.height;
      }
    });
  }

  // 가시성 변경 처리
  handleVisibilityChange() {
    if (document.hidden) {
      // 페이지가 숨겨졌을 때 업데이트 일시 중지
      console.log('페이지 숨김, 업데이트 일시 중지');
      healthService.stopHealthMonitoring();
    } else {
      // 페이지가 보일 때 업데이트 재개
      console.log('페이지 표시, 업데이트 재개');
      healthService.startHealthMonitoring();
    }
  }

  // 에러 처리 설정
  setupErrorHandling() {
    window.addEventListener('error', (event) => {
      if (event.error) {
        console.error('전역 에러:', event.error);
        this.showGlobalError('예기치 않은 에러가 발생했습니다');
      }
    });

    window.addEventListener('unhandledrejection', (event) => {
      if (event.reason) {
        console.error('처리되지 않은 promise 거부:', event.reason);
        this.showGlobalError('예기치 않은 에러가 발생했습니다');
      }
    });
  }

  // 백엔드 상태 알림 표시
  showBackendStatus(message, type) {
    // 상태 알림 토스트가 없으면 생성
    let statusToast = document.getElementById('backendStatusToast');
    if (!statusToast) {
      statusToast = document.createElement('div');
      statusToast.id = 'backendStatusToast';
      statusToast.className = 'backend-status-toast';
      document.body.appendChild(statusToast);
    }

    statusToast.textContent = message;
    statusToast.className = `backend-status-toast ${type}`;
    statusToast.classList.add('show');

    // 성공 메시지는 자동 숨김, 경고 및 에러는 더 오래 표시
    const timeout = type === 'success' ? 3000 : 8000;
    setTimeout(() => {
      statusToast.classList.remove('show');
    }, timeout);
  }

  // 전역 에러 메시지 표시
  showGlobalError(message) {
    // 에러 토스트가 없으면 생성
    let errorToast = document.getElementById('globalErrorToast');
    if (!errorToast) {
      errorToast = document.createElement('div');
      errorToast.id = 'globalErrorToast';
      errorToast.className = 'error-toast';
      document.body.appendChild(errorToast);
    }

    errorToast.textContent = message;
    errorToast.classList.add('show');

    setTimeout(() => {
      errorToast.classList.remove('show');
    }, 5000);
  }

  // 자원 정리
  cleanup() {
    console.log('애플리케이션 자원 정리 중...');
    
    // 모든 컴포넌트 폐기
    Object.values(this.components).forEach(component => {
      if (component && typeof component.dispose === 'function') {
        component.dispose();
      }
    });

    // 모든 WebSocket 연결 끊기
    wsService.disconnectAll();
    
    // 상태 모니터링 중지
    healthService.dispose();
  }

  // 공개 API
  getComponent(name) {
    return this.components[name];
  }

  isReady() {
    return this.isInitialized;
  }
}

// DOM이 준비되면 앱 초기화
document.addEventListener('DOMContentLoaded', () => {
  window.wifiDensePoseApp = new WiFiDensePoseApp();
  window.wifiDensePoseApp.init();
});

// 테스트를 위해 내보내기
export { WiFiDensePoseApp };
