// WiFi-DensePose UI를 위한 헬스(Health) 서비스

import { API_CONFIG } from '../config/api.config.js';
import { apiService } from './api.service.js';

export class HealthService {
  constructor() {
    this.healthCheckInterval = null;
    this.healthSubscribers = [];
    this.lastHealthStatus = null;
  }

  // 시스템 헬스 정보 획득
  async getSystemHealth() {
    const health = await apiService.get(API_CONFIG.ENDPOINTS.HEALTH.SYSTEM);
    this.lastHealthStatus = health;
    this.notifySubscribers(health);
    return health;
  }

  // 준비 상태(Readiness) 확인
  async checkReadiness() {
    return apiService.get(API_CONFIG.ENDPOINTS.HEALTH.READY);
  }

  // 생존 여부(Liveness) 확인
  async checkLiveness() {
    return apiService.get(API_CONFIG.ENDPOINTS.HEALTH.LIVE);
  }

  // 시스템 메트릭(CPU, 메모리 등) 획득
  async getSystemMetrics() {
    return apiService.get(API_CONFIG.ENDPOINTS.HEALTH.METRICS);
  }

  // 버전 정보 획득
  async getVersion() {
    return apiService.get(API_CONFIG.ENDPOINTS.HEALTH.VERSION);
  }

  // API 정보 획득
  async getApiInfo() {
    return apiService.get(API_CONFIG.ENDPOINTS.INFO);
  }

  // API 상태 획득
  async getApiStatus() {
    return apiService.get(API_CONFIG.ENDPOINTS.STATUS);
  }

  // 주기적 헬스 모니터링 시작
  startHealthMonitoring(intervalMs = 30000) {
    if (this.healthCheckInterval) {
      console.warn('헬스 모니터링이 이미 활성화되어 있습니다');
      return;
    }

    // 초기 체크 (실패 시 무시 — DensePose API가 실행 중이지 않을 수 있음)
    this.getSystemHealth().catch(() => {
      // DensePose API 미실행 — 센싱 전용 모드로 간주하고 폴링 건너뜀
      this._backendUnavailable = true;
    });

    // 백엔드에 접속 가능한 경우에만 주기적 체크 설정
    this.healthCheckInterval = setInterval(() => {
      if (this._backendUnavailable) return;
      this.getSystemHealth().catch(error => {
        this.notifySubscribers({
          status: 'error',
          error: error.message,
          timestamp: new Date().toISOString()
        });
      });
    }, intervalMs);
  }

  // 헬스 모니터링 중단
  stopHealthMonitoring() {
    if (this.healthCheckInterval) {
      clearInterval(this.healthCheckInterval);
      this.healthCheckInterval = null;
    }
  }

  // 헬스 업데이트 구독
  subscribeToHealth(callback) {
    this.healthSubscribers.push(callback);
    
    // 마지막으로 알려진 상태가 있으면 즉시 전송
    if (this.lastHealthStatus) {
      callback(this.lastHealthStatus);
    }
    
    // 구독 해제 함수 반환
    return () => {
      const index = this.healthSubscribers.indexOf(callback);
      if (index > -1) {
        this.healthSubscribers.splice(index, 1);
      }
    };
  }

  // 구독자들에게 알림 전송
  notifySubscribers(health) {
    this.healthSubscribers.forEach(callback => {
      try {
        callback(health);
      } catch (error) {
        console.error('헬스 구독자 콜백 실행 중 오류:', error);
      }
    });
  }

  // 시스템의 정상 작동 여부 확인
  isSystemHealthy() {
    if (!this.lastHealthStatus) {
      return null;
    }
    return this.lastHealthStatus.status === 'healthy';
  }

  // 특정 컴포넌트의 상태 획득
  getComponentStatus(componentName) {
    if (!this.lastHealthStatus?.components) {
      return null;
    }
    return this.lastHealthStatus.components[componentName];
  }

  // 자원 정리
  dispose() {
    this.stopHealthMonitoring();
    this.healthSubscribers = [];
    this.lastHealthStatus = null;
  }
}

// 싱글톤 인스턴스 생성
export const healthService = new HealthService();
