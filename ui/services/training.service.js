// WiFi-DensePose UI를 위한 훈련(Training) 서비스
// 훈련 수명 주기, 진행 상황 스트리밍, 그리고 CSI 녹화 데이터를 관리합니다.

import { buildWsUrl } from '../config/api.config.js';
import { apiService } from './api.service.js';

export class TrainingService {
  constructor() {
    this.progressSocket = null;
    this.listeners = {};
    this.logger = this.createLogger();
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[TRAIN-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[TRAIN-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[TRAIN-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[TRAIN-ERROR]', new Date().toISOString(), ...args)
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

  // --- 훈련 API 메서드들 ---

  // 훈련 세션 시작
  async startTraining(config) {
    try {
      this.logger.info('훈련 시작 중', { config });
      const data = await apiService.post('/api/v1/train/start', config);
      this.emit('training-started', data);
      return data;
    } catch (error) {
      this.logger.error('훈련 시작 실패', { error: error.message });
      throw error;
    }
  }

  // 실행 중인 훈련 중단
  async stopTraining() {
    try {
      this.logger.info('훈련 중단 중');
      const data = await apiService.post('/api/v1/train/stop', {});
      this.emit('training-stopped', data);
      return data;
    } catch (error) {
      this.logger.error('훈련 중단 실패', { error: error.message });
      throw error;
    }
  }

  // 현재 훈련 상태 조회
  async getTrainingStatus() {
    try {
      const data = await apiService.get('/api/v1/train/status');
      return data;
    } catch (error) {
      this.logger.error('훈련 상태 조회 실패', { error: error.message });
      throw error;
    }
  }

  // 사전 학습(Pretraining) 세션 시작
  async startPretraining(config) {
    try {
      this.logger.info('사전 학습 시작 중', { config });
      const data = await apiService.post('/api/v1/train/pretrain', config);
      this.emit('training-started', data);
      return data;
    } catch (error) {
      this.logger.error('사전 학습 시작 실패', { error: error.message });
      throw error;
    }
  }

  // LoRA 학습 세션 시작
  async startLoraTraining(config) {
    try {
      this.logger.info('LoRA 훈련 시작 중', { config });
      const data = await apiService.post('/api/v1/train/lora', config);
      this.emit('training-started', data);
      return data;
    } catch (error) {
      this.logger.error('LoRA 훈련 시작 실패', { error: error.message });
      throw error;
    }
  }

  // --- 녹화 API 메서드들 ---

  // 저장된 녹화 데이터 목록 조회
  async listRecordings() {
    try {
      const data = await apiService.get('/api/v1/recording/list');
      return data?.recordings ?? [];
    } catch (error) {
      this.logger.error('녹화 목록 조회 실패', { error: error.message });
      throw error;
    }
  }

  // 데이터 녹화 시작
  async startRecording(config) {
    try {
      this.logger.info('녹화 시작 중', { config });
      const data = await apiService.post('/api/v1/recording/start', config);
      this.emit('recording-started', data);
      return data;
    } catch (error) {
      this.logger.error('녹화 시작 실패', { error: error.message });
      throw error;
    }
  }

  // 녹화 중단
  async stopRecording() {
    try {
      this.logger.info('녹화 중단 중');
      const data = await apiService.post('/api/v1/recording/stop', {});
      this.emit('recording-stopped', data);
      return data;
    } catch (error) {
      this.logger.error('녹화 중단 실패', { error: error.message });
      throw error;
    }
  }

  // 특정 녹화 데이터 삭제
  async deleteRecording(id) {
    try {
      this.logger.info('녹화 데이터 삭제 중', { id });
      const data = await apiService.delete(
        `/api/v1/recording/${encodeURIComponent(id)}`
      );
      return data;
    } catch (error) {
      this.logger.error('녹화 삭제 실패', { id, error: error.message });
      throw error;
    }
  }

  // --- WebSocket 진행 상황 스트림 ---

  // 학습 진행 상황을 위한 WebSocket 연결
  connectProgressStream() {
    if (this.progressSocket) {
      this.logger.warn('진행 상황 스트림이 이미 연결되어 있습니다');
      return this.progressSocket;
    }

    const url = buildWsUrl('/ws/train/progress');
    this.logger.info('진행 상황 스트림 연결 중', { url });

    const ws = new WebSocket(url);

    ws.onopen = () => {
      this.logger.info('진행 상황 스트림 연결 성공');
      this.emit('progress-connected', {});
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        this.emit('progress', data);
      } catch (err) {
        this.logger.warn('진행 상황 메시지 파싱 실패', { error: err.message });
      }
    };

    ws.onerror = (error) => {
      this.logger.error('진행 상황 스트림 오류 발생', { error });
      this.emit('progress-error', { error });
    };

    ws.onclose = () => {
      this.logger.info('진행 상황 스트림 연결 종료됨');
      this.progressSocket = null;
      this.emit('progress-disconnected', {});
    };

    this.progressSocket = ws;
    return ws;
  }

  // 진행 상황 스트림 연결 해제
  disconnectProgressStream() {
    if (this.progressSocket) {
      this.progressSocket.close();
      this.progressSocket = null;
    }
  }

  // 자원 정리
  dispose() {
    this.disconnectProgressStream();
    this.listeners = {};
    this.logger.info('TrainingService 폐기됨');
  }
}

// 싱글톤 인스턴스 생성
export const trainingService = new TrainingService();
