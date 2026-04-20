// 백엔드 감지 유틸리티

import { API_CONFIG } from '../config/api.config.js';

export class BackendDetector {
  constructor() {
    this.isBackendAvailable = null;
    this.lastCheck = 0;
    this.checkInterval = 30000; // 30초마다 확인
    this.sensingOnlyMode = false; // DensePose API가 꺼져 있고 센싱 WS만 사용 가능할 때 true
  }

  // 실제 백엔드 사용 가능 여부 확인
  async checkBackendAvailability() {
    const now = Date.now();
    
    // 최근 확인 결과가 있으면 캐시된 값 사용
    if (this.isBackendAvailable !== null && (now - this.lastCheck) < this.checkInterval) {
      return this.isBackendAvailable;
    }

    try {
      console.log('🔍 백엔드 가용성 확인 중...');
      
      // 짧은 타임아웃을 설정하여 헬스 엔드포인트에 연결 시도
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 3000); // 3초 타임아웃
      
      const response = await fetch(`${API_CONFIG.BASE_URL}/health/live`, {
        method: 'GET',
        signal: controller.signal,
        headers: {
          'Accept': 'application/json'
        }
      });
      
      clearTimeout(timeoutId);
      
      if (response.ok) {
        this.isBackendAvailable = true;
        this.lastCheck = now;
        console.log('✅ 실제 백엔드 사용 가능');
        return true;
      } else {
        throw new Error(`백엔드가 상태 코드 ${response.status}로 응답함`);
      }
      
    } catch (error) {
      this.isBackendAvailable = false;
      this.lastCheck = now;
      
      if (error.name === 'AbortError') {
        console.log('⏱️ 백엔드 확인 타임아웃 - 사용 불가로 간주');
      } else {
        console.log(`❌ 백엔드 사용 불가: ${error.message}`);
      }
      
      return false;
    }
  }

  // 목(mock) 서버 사용 여부 결정
  async shouldUseMockServer() {
    // 목 서버가 명시적으로 활성화된 경우 항상 사용
    if (API_CONFIG.MOCK_SERVER.ENABLED) {
      console.log('🧪 목 서버 사용 중 (명시적 활성화)');
      return true;
    }

    // 자동 감지가 비활성화된 경우 절대 목 서버를 사용하지 않음
    if (!API_CONFIG.MOCK_SERVER.AUTO_DETECT) {
      console.log('🔌 실제 백엔드 사용 중 (자동 감지 비활성화)');
      return false;
    }

    // 백엔드 가용성 확인
    const backendAvailable = await this.checkBackendAvailability();
    
    if (backendAvailable) {
      console.log('🔌 실제 백엔드 사용 중 (감지 및 가용 확인됨)');
      return false;
    } else {
      console.log('🧪 목 서버 사용 중 (백엔드 연결 불가)');
      return true;
    }
  }

  // 적절한 베이스 URL 가져오기
  async getBaseUrl() {
    const useMock = await this.shouldUseMockServer();
    return useMock ? window.location.origin : API_CONFIG.BASE_URL;
  }

  // 새로운 확인 강제 실행
  forceCheck() {
    this.isBackendAvailable = null;
    this.lastCheck = 0;
  }
}

// 싱글톤 인스턴스 생성
export const backendDetector = new BackendDetector();
