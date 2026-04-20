// WiFi-DensePose UI를 위한 스트림(Stream) 서비스

import { API_CONFIG } from '../config/api.config.js';
import { apiService } from './api.service.js';

export class StreamService {
  // 스트리밍 상태 조회
  async getStatus() {
    return apiService.get(API_CONFIG.ENDPOINTS.STREAM.STATUS);
  }

  // 스트리밍 시작 (인증 필요)
  async start() {
    return apiService.post(API_CONFIG.ENDPOINTS.STREAM.START);
  }

  // 스트리밍 중단 (인증 필요)
  async stop() {
    return apiService.post(API_CONFIG.ENDPOINTS.STREAM.STOP);
  }

  // 연결된 클라이언트 목록 조회 (인증 필요)
  async getClients() {
    return apiService.get(API_CONFIG.ENDPOINTS.STREAM.CLIENTS);
  }

  // 특정 클라이언트 연결 강제 해제 (인증 필요)
  async disconnectClient(clientId) {
    const endpoint = API_CONFIG.ENDPOINTS.STREAM.DISCONNECT_CLIENT.replace('{client_id}', clientId);
    return apiService.delete(endpoint);
  }

  // 메시지 브로드캐스트 (인증 필요)
  async broadcast(message, options = {}) {
    const params = {
      stream_type: options.streamType,
      zone_ids: options.zoneIds?.join(',')
    };

    // 정의되지 않은(undefined) 값 제거
    Object.keys(params).forEach(key => 
      params[key] === undefined && delete params[key]
    );

    return apiService.post(
      API_CONFIG.ENDPOINTS.STREAM.BROADCAST, 
      message,
      { params }
    );
  }

  // 스트리밍 성능 지표 획득
  async getMetrics() {
    return apiService.get(API_CONFIG.ENDPOINTS.STREAM.METRICS);
  }
}

// 싱글톤 인스턴스 생성
export const streamService = new StreamService();
