// WiFi-DensePose UI를 위한 모델 서비스
// 모델 로딩, 목록 조회, LoRA 프로필 관리 및 생명주기 이벤트를 관리합니다.

import { apiService } from './api.service.js';

export class ModelService {
  constructor() {
    this.activeModel = null;
    this.listeners = {};
    this.logger = this.createLogger();
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[MODEL-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[MODEL-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[MODEL-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[MODEL-ERROR]', new Date().toISOString(), ...args)
    };
  }

  // --- 이벤트 이미터(Event emitter) 헬퍼 ---

  on(event, callback) {
    if (!this.listeners[event]) {
      this.listeners[event] = [];
    }
    this.listeners[event].push(callback);
    return () => this.off(event, callback);
  }

  off(event, callback) {
    if (!this.listeners[event]) return;
    this.listeners[event] = this.listeners[event].filter(cb => cb !== callback);
  }

  emit(event, data) {
    if (!this.listeners[event]) return;
    this.listeners[event].forEach(cb => {
      try { cb(data); } catch (err) { this.logger.error('리스너 실행 오류', { event, err }); }
    });
  }

  // --- API 메서드들 ---

  // 사용 가능한 모델 목록 조회
  async listModels() {
    try {
      const data = await apiService.get('/api/v1/models');
      this.logger.info('모델 목록 조회 완료', { count: data?.models?.length ?? 0 });
      return data;
    } catch (error) {
      this.logger.error('모델 목록 조회 실패', { error: error.message });
      throw error;
    }
  }

  // 특정 모델 상세 정보 조회
  async getModel(id) {
    try {
      const data = await apiService.get(`/api/v1/models/${encodeURIComponent(id)}`);
      return data;
    } catch (error) {
      this.logger.error('모델 정보 조회 실패', { id, error: error.message });
      throw error;
    }
  }

  // 모델 로드
  async loadModel(modelId) {
    try {
      this.logger.info('모델 로딩 중', { modelId });
      const data = await apiService.post('/api/v1/models/load', { model_id: modelId });
      this.activeModel = { model_id: modelId };
      this.emit('model-loaded', { model_id: modelId });
      return data;
    } catch (error) {
      this.logger.error('모델 로드 실패', { modelId, error: error.message });
      throw error;
    }
  }

  // 모델 언로드
  async unloadModel() {
    try {
      this.logger.info('모델 언로드 중');
      const data = await apiService.post('/api/v1/models/unload', {});
      this.activeModel = null;
      this.emit('model-unloaded', {});
      return data;
    } catch (error) {
      this.logger.error('모델 언로드 실패', { error: error.message });
      throw error;
    }
  }

  // 현재 활성화된 모델 정보 조회
  async getActiveModel() {
    try {
      const data = await apiService.get('/api/v1/models/active');
      this.activeModel = data || null;
      return this.activeModel;
    } catch (error) {
      if (error.status === 404) {
        this.activeModel = null;
        return null;
      }
      this.logger.error('활성 모델 조회 실패', { error: error.message });
      throw error;
    }
  }

  // LoRA 프로필 활성화
  async activateLoraProfile(modelId, profileName) {
    try {
      this.logger.info('LoRA 프로필 활성화 중', { modelId, profileName });
      const data = await apiService.post(
        '/api/v1/models/lora/activate',
        { model_id: modelId, profile_name: profileName }
      );
      this.emit('lora-activated', { model_id: modelId, profile: profileName });
      return data;
    } catch (error) {
      this.logger.error('LoRA 활성화 실패', { modelId, profileName, error: error.message });
      throw error;
    }
  }

  // 사용 가능한 LoRA 프로필 목록 조회
  async getLoraProfiles() {
    try {
      const data = await apiService.get('/api/v1/models/lora/profiles');
      return data?.profiles ?? [];
    } catch (error) {
      this.logger.error('LoRA 프로필 목록 조회 실패', { error: error.message });
      throw error;
    }
  }

  // 모델 삭제
  async deleteModel(id) {
    try {
      this.logger.info('모델 삭제 중', { id });
      const data = await apiService.delete(`/api/v1/models/${encodeURIComponent(id)}`);
      return data;
    } catch (error) {
      this.logger.error('모델 삭제 실패', { id, error: error.message });
      throw error;
    }
  }

  // 자원 정리
  dispose() {
    this.listeners = {};
    this.activeModel = null;
    this.logger.info('ModelService 폐기됨');
  }
}

// 싱글톤 인스턴스 생성
export const modelService = new ModelService();
