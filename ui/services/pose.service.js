// WiFi-DensePose UI를 위한 포즈 서비스

import { API_CONFIG } from '../config/api.config.js';
import { apiService } from './api.service.js';
import { wsService } from './websocket.service.js';

export class PoseService {
  constructor() {
    this.streamConnection = null;
    this.eventConnection = null;
    this.poseSubscribers = [];
    this.eventSubscribers = [];
    this.connectionState = 'disconnected';
    this.lastPoseData = null;
    this.performanceMetrics = {
      messageCount: 0,
      errorCount: 0,
      lastUpdateTime: null,
      averageLatency: 0,
      droppedFrames: 0
    };
    this.validationErrors = [];
    this.logger = this.createLogger();

    // 모델 추론 모드 트래킹
    this.modelActive = false;

    // 설정 정보
    this.config = {
      enableValidation: true,
      enablePerformanceTracking: true,
      maxValidationErrors: 10,
      confidenceThreshold: 0.3,
      confidenceThresholdModelInference: 0.15,
      maxPersons: 10,
      timeoutMs: 5000
    };
  }

  createLogger() {
    return {
      debug: (...args) => console.debug('[POSE-DEBUG]', new Date().toISOString(), ...args),
      info: (...args) => console.info('[POSE-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[POSE-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[POSE-ERROR]', new Date().toISOString(), ...args)
    };
  }

  // 현재 포즈 추정치 획득
  async getCurrentPose(options = {}) {
    const params = {
      zone_ids: options.zoneIds?.join(','),
      confidence_threshold: options.confidenceThreshold,
      max_persons: options.maxPersons,
      include_keypoints: options.includeKeypoints,
      include_segmentation: options.includeSegmentation
    };

    // 정의되지 않은(undefined) 값 제거
    Object.keys(params).forEach(key => 
      params[key] === undefined && delete params[key]
    );

    return apiService.get(API_CONFIG.ENDPOINTS.POSE.CURRENT, params);
  }

  // 포즈 분석 (인증 필요)
  async analyzePose(request) {
    return apiService.post(API_CONFIG.ENDPOINTS.POSE.ANALYZE, request);
  }

  // 구역 점유 정보 획득
  async getZoneOccupancy(zoneId) {
    const endpoint = API_CONFIG.ENDPOINTS.POSE.ZONE_OCCUPANCY.replace('{zone_id}', zoneId);
    return apiService.get(endpoint);
  }

  // 구역 요약 정보 획득
  async getZonesSummary() {
    return apiService.get(API_CONFIG.ENDPOINTS.POSE.ZONES_SUMMARY);
  }

  // 과거 데이터 조회 (인증 필요)
  async getHistoricalData(request) {
    return apiService.post(API_CONFIG.ENDPOINTS.POSE.HISTORICAL, request);
  }

  // 최근 활동 내역 조회
  async getActivities(options = {}) {
    const params = {
      zone_id: options.zoneId,
      limit: options.limit || 50
    };

    // 정의되지 않은(undefined) 값 제거
    Object.keys(params).forEach(key => 
      params[key] === undefined && delete params[key]
    );

    return apiService.get(API_CONFIG.ENDPOINTS.POSE.ACTIVITIES, params);
  }

  // 시스템 캘리브레이션 (인증 필요)
  async calibrate() {
    return apiService.post(API_CONFIG.ENDPOINTS.POSE.CALIBRATE);
  }

  // 캘리브레이션 상태 확인 (인증 필요)
  async getCalibrationStatus() {
    return apiService.get(API_CONFIG.ENDPOINTS.POSE.CALIBRATION_STATUS);
  }

  // 포즈 통계 데이터 획득
  async getStats(hours = 24) {
    return apiService.get(API_CONFIG.ENDPOINTS.POSE.STATS, { hours });
  }

  // 포즈 스트림 시작
  async startPoseStream(options = {}) {
    if (this.streamConnection) {
      this.logger.warn('포즈 스트림이 이미 활성화되어 있습니다', { connectionId: this.streamConnection });
      return this.streamConnection;
    }

    this.logger.info('포즈 스트림 시작 중', { options });
    this.resetPerformanceMetrics();

    // 옵션 유효성 검사
    const validationResult = this.validateStreamOptions(options);
    if (!validationResult.valid) {
      throw new Error(`유효하지 않은 스트림 옵션: ${validationResult.errors.join(', ')}`);
    }

    // 모델 추론이 활성화된 경우 더 낮은 신뢰도 임계값 사용
    const defaultThreshold = this.modelActive
      ? this.config.confidenceThresholdModelInference
      : this.config.confidenceThreshold;

    const params = {
      zone_ids: options.zoneIds?.join(','),
      min_confidence: options.minConfidence || defaultThreshold,
      max_fps: options.maxFps || 30,
      token: options.token || apiService.authToken
    };

    // 정의되지 않은(undefined) 값 제거
    Object.keys(params).forEach(key => 
      params[key] === undefined && delete params[key]
    );

    try {
      this.connectionState = 'connecting';
      this.notifyConnectionState('connecting');

      this.streamConnection = await wsService.connect(
        API_CONFIG.ENDPOINTS.STREAM.WS_POSE,
        params,
        {
          onOpen: (event) => {
            this.logger.info('포즈 스트림이 성공적으로 연결되었습니다');
            this.connectionState = 'connected';
            this.notifyConnectionState('connected');
            this.notifyPoseSubscribers({ type: 'connected', event });
          },
          onMessage: (data) => {
            this.handlePoseMessage(data);
          },
          onError: (error) => {
            this.logger.error('포즈 스트림 오류 발생', { error });
            this.connectionState = 'error';
            this.performanceMetrics.errorCount++;
            this.notifyConnectionState('error', error);
            this.notifyPoseSubscribers({ type: 'error', error });
          },
          onClose: (event) => {
            this.logger.info('포즈 스트림 연결이 끊겼습니다', { event });
            this.connectionState = 'disconnected';
            this.streamConnection = null;
            this.notifyConnectionState('disconnected', event);
            this.notifyPoseSubscribers({ type: 'disconnected', event });
          }
        }
      );

      // 연결 상태 모니터링 설정
      if (this.streamConnection) {
        this.setupConnectionStateMonitoring();
      }

      this.logger.info('포즈 스트림이 시작되었습니다', { connectionId: this.streamConnection });
      return this.streamConnection;
    } catch (error) {
      this.logger.error('포즈 스트림 시작 실패', { error: error.message });
      this.connectionState = 'failed';
      this.notifyConnectionState('failed', error);
      throw error;
    }
  }

  validateStreamOptions(options) {
    const errors = [];

    if (options.zoneIds && !Array.isArray(options.zoneIds)) {
      errors.push('zoneIds는 배열이어야 합니다');
    }

    if (options.minConfidence !== undefined) {
      if (typeof options.minConfidence !== 'number' || options.minConfidence < 0 || options.minConfidence > 1) {
        errors.push('minConfidence는 0에서 1 사이의 숫자여야 합니다');
      }
    }

    if (options.maxFps !== undefined) {
      if (typeof options.maxFps !== 'number' || options.maxFps <= 0 || options.maxFps > 60) {
        errors.push('maxFps는 1에서 60 사이의 숫자여야 합니다');
      }
    }

    return {
      valid: errors.length === 0,
      errors
    };
  }

  setupConnectionStateMonitoring() {
    if (!this.streamConnection) return;

    // 연결 상태 변경 모니터링
    wsService.onConnectionStateChange(this.streamConnection, (state, data) => {
      this.logger.debug('WebSocket 연결 상태 변경됨', { state, data });
      this.connectionState = state;
      this.notifyConnectionState(state, data);
    });
  }

  notifyConnectionState(state, data = null) {
    this.logger.debug('연결 상태 알림', { state, data });
    this.notifyPoseSubscribers({ 
      type: 'connection_state', 
      state, 
      data,
      metrics: this.getPerformanceMetrics() 
    });
  }

  // 포즈 스트림 중단
  stopPoseStream() {
    if (this.streamConnection) {
      wsService.disconnect(this.streamConnection);
      this.streamConnection = null;
    }
  }

  // 포즈 업데이트 구독
  subscribeToPoseUpdates(callback) {
    this.poseSubscribers.push(callback);
    
    // 구독 해제 함수 반환
    return () => {
      const index = this.poseSubscribers.indexOf(callback);
      if (index > -1) {
        this.poseSubscribers.splice(index, 1);
      }
    };
  }

  // 포즈 스트림 메시지 처리
  handlePoseMessage(data) {
    const startTime = performance.now();
    this.performanceMetrics.messageCount++;
    
    this.logger.debug('포즈 메시지 수신됨', { 
      type: data.type, 
      messageCount: this.performanceMetrics.messageCount 
    });
    
    try {
      // 메시지 구조 검증
      if (this.config.enableValidation) {
        const validationResult = this.validatePoseMessage(data);
        if (!validationResult.valid) {
          this.addValidationError(`유효하지 않은 메시지 구조: ${validationResult.errors.join(', ')}`);
          return;
        }
      }

      const { type, payload, data: messageData, zone_id, timestamp } = data;
      
      // payload (이전 형식) 및 data (신규 형식) 속성 모두 대응
      const actualData = payload || messageData;

      // 성능 지표 업데이트
      if (this.config.enablePerformanceTracking) {
        this.updatePerformanceMetrics(startTime, timestamp);
      }

      switch (type) {
        case 'connection_established':
          this.logger.info('WebSocket 연결 수립됨');
          this.notifyPoseSubscribers({
            type: 'connected',
            data: { status: 'connected' }
          });
          break;

        case 'pose_data':
          this.logger.debug('포즈 데이터 처리 중', { zone_id, hasData: !!actualData });
          
          // 포즈 데이터 검증
          if (this.config.enableValidation && actualData) {
            const poseValidation = this.validatePoseData(actualData);
            if (!poseValidation.valid) {
              this.addValidationError(`유효하지 않은 포즈 데이터: ${poseValidation.errors.join(', ')}`);
              return;
            }
          }
          
          // 구역 기반 WebSocket 형식을 REST API 형식으로 변환
          const convertedData = this.convertZoneDataToRestFormat(actualData, zone_id, data);
          this.lastPoseData = convertedData;
          
          this.logger.debug('포즈 데이터 변환 완료', { 
            personsCount: convertedData.persons?.length || 0,
            zones: Object.keys(convertedData.zone_summary || {})
          });
          
          this.notifyPoseSubscribers({
            type: 'pose_update',
            data: convertedData
          });
          break;

        case 'historical_data':
          this.logger.debug('과거 데이터 수신됨');
          this.notifyPoseSubscribers({
            type: 'historical_update',
            data: actualData
          });
          break;

        case 'zone_statistics':
          this.logger.debug('구역 통계 수신됨');
          this.notifyPoseSubscribers({
            type: 'zone_stats',
            data: actualData
          });
          break;

        case 'system_event':
          this.logger.debug('시스템 이벤트 수신됨');
          this.notifyPoseSubscribers({
            type: 'system_event',
            data: actualData
          });
          break;

        case 'pong':
          // 하트비트 응답 처리
          this.logger.debug('하트비트 응답 수신됨');
          break;

        default:
          this.logger.warn('알 수 없는 포즈 메시지 유형', { type, data });
          this.notifyPoseSubscribers({
            type: 'unknown_message',
            data: { originalType: type, originalData: data }
          });
      }
    } catch (error) {
      this.logger.error('포즈 메시지 처리 중 오류 발생', { error: error.message, data });
      this.performanceMetrics.errorCount++;
      this.addValidationError(`메시지 처리 오류: ${error.message}`);
      
      this.notifyPoseSubscribers({
        type: 'error',
        error: error,
        data: { originalMessage: data }
      });
    }
  }

  validatePoseMessage(message) {
    const errors = [];

    if (!message || typeof message !== 'object') {
      errors.push('메시지는 객체여야 합니다');
      return { valid: false, errors };
    }

    if (!message.type || typeof message.type !== 'string') {
      errors.push('메시지는 유효한 유형(type) 문자열을 가져야 합니다');
    }

    return {
      valid: errors.length === 0,
      errors
    };
  }

  validatePoseData(poseData) {
    const errors = [];

    if (!poseData || typeof poseData !== 'object') {
      errors.push('포즈 데이터는 객체여야 합니다');
      return { valid: false, errors };
    }

    if (poseData.pose && poseData.pose.persons) {
      const persons = poseData.pose.persons;
      if (!Array.isArray(persons)) {
        errors.push('persons는 배열이어야 합니다');
      } else if (persons.length > this.config.maxPersons) {
        errors.push(`너무 많은 인원이 감지되었습니다 (${persons.length} > ${this.config.maxPersons})`);
      }

      // 개별 인원 데이터 검증
      persons.forEach((person, index) => {
        if (!person || typeof person !== 'object') {
          errors.push(`인원 ${index}은 객체여야 합니다`);
        } else {
          if (person.confidence !== undefined && 
              (typeof person.confidence !== 'number' || person.confidence < 0 || person.confidence > 1)) {
            errors.push(`인원 ${index}의 신뢰도는 0에서 1 사이여야 합니다`);
          }
        }
      });
    }

    return {
      valid: errors.length === 0,
      errors
    };
  }

  updatePerformanceMetrics(startTime, messageTimestamp) {
    const processingTime = performance.now() - startTime;
    this.performanceMetrics.lastUpdateTime = Date.now();

    // 타임스탬프가 제공된 경우 지연 시간(latency) 계산
    if (messageTimestamp) {
      const messageTime = new Date(messageTimestamp).getTime();
      const currentTime = Date.now();
      const latency = currentTime - messageTime;
      
      // 평균 지연 시간 업데이트 (단순 이동 평균)
      if (this.performanceMetrics.averageLatency === 0) {
        this.performanceMetrics.averageLatency = latency;
      } else {
        this.performanceMetrics.averageLatency = 
          (this.performanceMetrics.averageLatency * 0.9) + (latency * 0.1);
      }
    }
  }

  addValidationError(error) {
    this.validationErrors.push({
      error,
      timestamp: Date.now(),
      messageCount: this.performanceMetrics.messageCount
    });

    // 최근 에러만 유지
    if (this.validationErrors.length > this.config.maxValidationErrors) {
      this.validationErrors = this.validationErrors.slice(-this.config.maxValidationErrors);
    }

    this.logger.warn('검증 오류 발생', { error });
  }

  resetPerformanceMetrics() {
    this.performanceMetrics = {
      messageCount: 0,
      errorCount: 0,
      lastUpdateTime: null,
      averageLatency: 0,
      droppedFrames: 0
    };
    this.validationErrors = [];
    this.logger.debug('성능 지표 초기화됨');
  }

  getPerformanceMetrics() {
    return {
      ...this.performanceMetrics,
      validationErrors: this.validationErrors.length,
      connectionState: this.connectionState
    };
  }

  // 구역 기반 WebSocket 데이터를 REST API 형식으로 변환
  convertZoneDataToRestFormat(zoneData, zoneId, originalMessage) {
    console.log('🔧 구역 데이터 변환 중:', { zoneData, zoneId, originalMessage });
    
    if (!zoneData || !zoneData.pose) {
      console.log('⚠️ 구역 데이터에 포즈 정보가 없음, 빈 결과 반환');
      return {
        timestamp: originalMessage.timestamp || new Date().toISOString(),
        frame_id: `ws_frame_${Date.now()}`,
        persons: [],
        zone_summary: {},
        processing_time_ms: 0,
        metadata: { mock_data: false, source: 'websocket' }
      };
    }

    // 이 메시지의 포즈 소스 결정
    const poseSource = originalMessage.pose_source || zoneData.pose_source || null;

    // 포즈 소스에 따른 신뢰도 임계값 선택
    const threshold = (poseSource === 'model_inference' || this.modelActive)
      ? this.config.confidenceThresholdModelInference
      : this.config.confidenceThreshold;

    // 소스 인식 필터링을 적용하여 구역 데이터에서 인원 추출
    const rawPersons = zoneData.pose.persons || [];
    const persons = rawPersons.filter(p => p.confidence === undefined || p.confidence >= threshold);
    console.log('추출된 인원:', persons.length, '/', rawPersons.length, '(임계값:', threshold, ')');
    
    // 구역 요약 정보 생성
    const zoneSummary = {};
    if (zoneId && persons.length > 0) {
      zoneSummary[zoneId] = persons.length;
    }
    console.log('📍 구역 요약:', zoneSummary);

    const result = {
      timestamp: originalMessage.timestamp || new Date().toISOString(),
      frame_id: zoneData.metadata?.frame_id || `ws_frame_${Date.now()}`,
      persons: persons,
      zone_summary: zoneSummary,
      processing_time_ms: zoneData.metadata?.processing_time_ms || 0,
      pose_source: poseSource,
      metadata: {
        mock_data: false,
        source: 'websocket',
        zone_id: zoneId,
        confidence: zoneData.confidence,
        activity: zoneData.activity
      }
    };
    
    console.log('✅ 최종 변환 결과:', result);
    return result;
  }

  // 포즈 구독자들에게 알림
  notifyPoseSubscribers(update) {
    this.poseSubscribers.forEach(callback => {
      try {
        callback(update);
      } catch (error) {
        console.error('포즈 구독자 콜백 실행 중 오류:', error);
      }
    });
  }

  // 이벤트 스트림 시작
  startEventStream(options = {}) {
    if (this.eventConnection) {
      console.warn('이벤트 스트림이 이미 활성화되어 있습니다');
      return this.eventConnection;
    }

    const params = {
      event_types: options.eventTypes?.join(','),
      zone_ids: options.zoneIds?.join(','),
      token: options.token || apiService.authToken
    };

    // 정의되지 않은(undefined) 값 제거
    Object.keys(params).forEach(key => 
      params[key] === undefined && delete params[key]
    );

    this.eventConnection = wsService.connect(
      API_CONFIG.ENDPOINTS.STREAM.WS_EVENTS,
      params,
      {
        onOpen: () => {
          console.log('이벤트 스트림 연결됨');
          this.notifyEventSubscribers({ type: 'connected' });
        },
        onMessage: (data) => {
          this.handleEventMessage(data);
        },
        onError: (error) => {
          console.error('이벤트 스트림 오류:', error);
          this.notifyEventSubscribers({ type: 'error', error });
        },
        onClose: () => {
          console.log('이벤트 스트림 연결 해제됨');
          this.eventConnection = null;
          this.notifyEventSubscribers({ type: 'disconnected' });
        }
      }
    );

    return this.eventConnection;
  }

  // 이벤트 스트림 중단
  stopEventStream() {
    if (this.eventConnection) {
      wsService.disconnect(this.eventConnection);
      this.eventConnection = null;
    }
  }

  // 이벤트 구독
  subscribeToEvents(callback) {
    this.eventSubscribers.push(callback);
    
    // 구독 해제 함수 반환
    return () => {
      const index = this.eventSubscribers.indexOf(callback);
      if (index > -1) {
        this.eventSubscribers.splice(index, 1);
      }
    };
  }

  // 이벤트 스트림 메시지 처리
  handleEventMessage(data) {
    this.notifyEventSubscribers({
      type: 'event',
      data
    });
  }

  // 이벤트 구독자들에게 알림
  notifyEventSubscribers(update) {
    this.eventSubscribers.forEach(callback => {
      try {
        callback(update);
      } catch (error) {
        console.error('이벤트 구독자 콜백 실행 중 오류:', error);
      }
    });
  }

  // 스트림 설정 업데이트
  updateStreamConfig(connectionId, config) {
    wsService.sendCommand(connectionId, 'update_config', config);
  }

  // 스트림 상태 요청
  requestStreamStatus(connectionId) {
    wsService.sendCommand(connectionId, 'get_status');
  }

  // 유틸리티 메서드들
  getConnectionState() {
    return this.connectionState;
  }

  getLastPoseData() {
    return this.lastPoseData;
  }

  getValidationErrors() {
    return [...this.validationErrors];
  }

  clearValidationErrors() {
    this.validationErrors = [];
    this.logger.info('검증 오류 목록이 초기화되었습니다');
  }

  updateConfig(newConfig) {
    this.config = { ...this.config, ...newConfig };
    this.logger.info('설정이 업데이트되었습니다', { config: this.config });
  }

  // 모델 추론 모드 활성화/비활성화.
  // 모델 추론이 활성화되면, 원시 신호 기반 휴리스틱보다 더 신뢰할 수 있는 
  // 탐지 결과를 생성하므로 신뢰도 임계값을 낮춥니다.
  setModelMode(active) {
    this.modelActive = !!active;
    this.logger.info('모델 모드 업데이트됨', { modelActive: this.modelActive });
  }

  // 헬스 체크
  async healthCheck() {
    try {
      const stats = await this.getStats(1);
      return {
        healthy: true,
        connectionState: this.connectionState,
        lastUpdate: this.performanceMetrics.lastUpdateTime,
        messageCount: this.performanceMetrics.messageCount,
        errorCount: this.performanceMetrics.errorCount,
        apiHealthy: !!stats
      };
    } catch (error) {
      return {
        healthy: false,
        error: error.message,
        connectionState: this.connectionState,
        lastUpdate: this.performanceMetrics.lastUpdateTime
      };
    }
  }

  // 강제 재연결
  async reconnectStream() {
    if (!this.streamConnection) {
      throw new Error('재연결할 활성 스트림 연결이 없습니다');
    }

    this.logger.info('스트림 강제 재연결 시도 중');
    
    // 옵션 유지를 위해 현재 연결 통계 획득
    const stats = wsService.getConnectionStats(this.streamConnection);
    if (!stats) {
      throw new Error('재연결을 위한 연결 통계를 가져올 수 없습니다');
    }

    // URL 파라미터에서 원본 옵션 추출
    const url = new URL(stats.url);
    const params = Object.fromEntries(url.searchParams);
    
    const options = {
      zoneIds: params.zone_ids ? params.zone_ids.split(',') : undefined,
      minConfidence: params.min_confidence ? parseFloat(params.min_confidence) : undefined,
      maxFps: params.max_fps ? parseInt(params.max_fps) : undefined,
      token: params.token
    };

    // 현재 스트림 중단
    this.stopPoseStream();

    // 동일한 옵션으로 새로운 스트림 시작
    return this.startPoseStream(options);
  }

  // 리소스 정리
  dispose() {
    this.logger.info('포즈 서비스 폐기 중');
    this.stopPoseStream();
    this.stopEventStream();
    this.poseSubscribers = [];
    this.eventSubscribers = [];
    this.connectionState = 'disconnected';
    this.lastPoseData = null;
    this.resetPerformanceMetrics();
  }
}

// 싱글톤 인스턴스 생성
export const poseService = new PoseService();
