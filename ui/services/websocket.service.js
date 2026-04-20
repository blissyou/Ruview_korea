// WiFi-DensePose UI를 위한 WebSocket 서비스

import { API_CONFIG, buildWsUrl } from '../config/api.config.js';
import { backendDetector } from '../utils/backend-detector.js';

export class WebSocketService {
  constructor() {
    this.connections = new Map();
    this.messageHandlers = new Map();
    this.reconnectAttempts = new Map();
    this.connectionStateCallbacks = new Map();
    this.logger = this.createLogger();
    
    // 설정 정보
    this.config = {
      heartbeatInterval: 30000, // 30초
      connectionTimeout: 10000, // 10초
      maxReconnectAttempts: 10,
      reconnectDelays: [1000, 2000, 4000, 8000, 16000, 30000], // 최대 30초까지 지수 백오프 적용
      enableDebugLogging: true
    };
  }

  createLogger() {
    return {
      debug: (...args) => {
        if (this.config.enableDebugLogging) {
          console.debug('[WS-DEBUG]', new Date().toISOString(), ...args);
        }
      },
      info: (...args) => console.info('[WS-INFO]', new Date().toISOString(), ...args),
      warn: (...args) => console.warn('[WS-WARN]', new Date().toISOString(), ...args),
      error: (...args) => console.error('[WS-ERROR]', new Date().toISOString(), ...args)
    };
  }

  // WebSocket 엔드포인트에 연결
  async connect(endpoint, params = {}, handlers = {}) {
    this.logger.debug('WebSocket 연결 시도 중', { endpoint, params });
    
    // 목(mock) WebSocket 사용 여부 결정
    const useMock = await backendDetector.shouldUseMockServer();
    
    let url;
    if (useMock) {
      // 목 WebSocket URL 사용 (UI와 동일한 오리진에서 제공)
      url = buildWsUrl(endpoint, params).replace('localhost:8000', window.location.host);
      this.logger.info('목 WebSocket 서버 사용 중', { url });
    } else {
      // 실제 백엔드 WebSocket URL 사용
      url = buildWsUrl(endpoint, params);
      this.logger.info('실제 백엔드 WebSocket 서버 사용 중', { url });
    }
    
    // 이미 연결되어 있는지 확인
    if (this.connections.has(url)) {
      this.logger.warn(`이미 ${url}에 연결되어 있습니다`);
      return this.connections.get(url).id;
    }

    // 연결 데이터 구조 먼저 생성
    const connectionId = this.generateId();
    const connectionData = {
      id: connectionId,
      ws: null,
      url,
      handlers,
      status: 'connecting',
      lastPing: null,
      reconnectTimer: null,
      connectionTimer: null,
      heartbeatTimer: null,
      connectionStartTime: Date.now(),
      lastActivity: Date.now(),
      messageCount: 0,
      errorCount: 0
    };

    this.connections.set(url, connectionData);

    try {
      // 타임아웃이 포함된 WebSocket 연결 생성
      const ws = await this.createWebSocketWithTimeout(url);
      connectionData.ws = ws;

      // 이벤트 핸들러 설정 (onopen/onmessage 등을 대체)
      this.setupEventHandlers(url, ws, handlers);

      // 이 시점에서 WebSocket은 이미 열려 있음 (createWebSocketWithTimeout이
      // 원래의 onopen에서 resolve되었기 때문). setupEventHandlers가 onopen을 대체했으므로,
      // 새로운 핸들러는 실행되지 않음. 수동으로 연결 성공 경로를 트리거함.
      if (ws.readyState === WebSocket.OPEN) {
        connectionData.status = 'connected';
        connectionData.lastActivity = Date.now();
        this.reconnectAttempts.set(url, 0);
        this.notifyConnectionState(url, 'connected');
        if (handlers.onOpen) {
          try { handlers.onOpen(new Event('open')); } catch (e) {
            this.logger.error('onOpen 핸들러 실행 중 오류 발생', { url, error: e.message });
          }
        }
      }

      // 하트비트 시작
      this.startHeartbeat(url);

      this.logger.info('WebSocket 연결 시작됨', { connectionId, url });
      return connectionId;
    } catch (error) {
      this.logger.error('WebSocket 연결 생성 실패', { url, error: error.message });
      this.connections.delete(url);
      this.notifyConnectionState(url, 'failed', error);
      throw error;
    }
  }

  async createWebSocketWithTimeout(url) {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(url);
      const timeout = setTimeout(() => {
        ws.close();
        reject(new Error(`${this.config.connectionTimeout}ms 후 연결 타임아웃 발생`));
      }, this.config.connectionTimeout);

      ws.onopen = () => {
        clearTimeout(timeout);
        resolve(ws);
      };

      ws.onerror = (error) => {
        clearTimeout(timeout);
        reject(new Error(`WebSocket 연결 실패: ${error.message || '알 수 없는 오류'}`));
      };
    });
  }

  // WebSocket 이벤트 핸들러 설정
  setupEventHandlers(url, ws, handlers) {
    const connection = this.connections.get(url);

    ws.onopen = (event) => {
      const connectionTime = Date.now() - connection.connectionStartTime;
      this.logger.info(`WebSocket이 성공적으로 연결되었습니다`, { url, connectionTime });
      
      connection.status = 'connected';
      connection.lastActivity = Date.now();
      this.reconnectAttempts.set(url, 0);
      
      this.notifyConnectionState(url, 'connected');
      
      if (handlers.onOpen) {
        try {
          handlers.onOpen(event);
        } catch (error) {
          this.logger.error('onOpen 핸들러 실행 중 오류 발생', { url, error: error.message });
        }
      }
    };

    ws.onmessage = (event) => {
      connection.lastActivity = Date.now();
      connection.messageCount++;
      
      this.logger.debug('메시지 수신됨', { url, messageCount: connection.messageCount });
      
      try {
        const data = JSON.parse(event.data);
        
        // 다양한 메시지 유형 처리
        this.handleMessage(url, data);
        
        if (handlers.onMessage) {
          handlers.onMessage(data);
        }
      } catch (error) {
        connection.errorCount++;
        this.logger.error('WebSocket 메시지 파싱 실패', { 
          url, 
          error: error.message, 
          rawData: event.data.substring(0, 200),
          errorCount: connection.errorCount 
        });
        
        if (handlers.onError) {
          handlers.onError(new Error(`메시지 파싱 오류: ${error.message}`));
        }
      }
    };

    ws.onerror = (event) => {
      connection.errorCount++;
      this.logger.error(`WebSocket 오류 발생`, { 
        url, 
        errorCount: connection.errorCount,
        readyState: ws.readyState 
      });
      
      connection.status = 'error';
      this.notifyConnectionState(url, 'error', event);
      
      if (handlers.onError) {
        try {
          handlers.onError(event);
        } catch (error) {
          this.logger.error('onError 핸들러 실행 중 오류 발생', { url, error: error.message });
        }
      }
    };

    ws.onclose = (event) => {
      const { code, reason, wasClean } = event;
      this.logger.info(`WebSocket 연결 종료됨`, { url, code, reason, wasClean });
      
      connection.status = 'closed';
      
      // 타이머 정리
      this.clearConnectionTimers(url);
      
      this.notifyConnectionState(url, 'closed', event);
      
      if (handlers.onClose) {
        try {
          handlers.onClose(event);
        } catch (error) {
          this.logger.error('onClose 핸들러 실행 중 오류 발생', { url, error: error.message });
        }
      }
      
      // 의도적인 종료가 아닌 경우 재연결 시도
      if (!wasClean && this.shouldReconnect(url)) {
        this.scheduleReconnect(url);
      } else {
        this.cleanupConnection(url);
      }
    };
  }

  // 수신 메시지 처리
  handleMessage(url, data) {
    const { type, payload } = data;

    // 시스템 메시지 처리
    switch (type) {
      case 'pong':
        this.handlePong(url);
        break;
      
      case 'connection_established':
        console.log('연결 수립됨:', payload);
        break;
      
      case 'error':
        console.error('WebSocket 오류 메시지:', payload);
        break;
    }

    // 등록된 메시지 핸들러 호출
    const handlers = this.messageHandlers.get(url) || [];
    handlers.forEach(handler => handler(data));
  }

  // WebSocket을 통해 메시지 전송
  send(connectionId, message) {
    const connection = this.findConnectionById(connectionId);
    
    if (!connection) {
      throw new Error(`연결 ${connectionId}를 찾을 수 없습니다`);
    }

    if (connection.status !== 'connected') {
      throw new Error(`연결 ${connectionId}가 활성 상태가 아닙니다`);
    }

    const data = typeof message === 'string' 
      ? message 
      : JSON.stringify(message);

    connection.ws.send(data);
  }

  // 명령(Command) 메시지 전송
  sendCommand(connectionId, command, payload = {}) {
    this.send(connectionId, {
      type: command,
      payload,
      timestamp: new Date().toISOString()
    });
  }

  // 메시지 핸들러 등록
  onMessage(connectionId, handler) {
    const connection = this.findConnectionById(connectionId);
    
    if (!connection) {
      throw new Error(`연결 ${connectionId}를 찾을 수 없습니다`);
    }

    if (!this.messageHandlers.has(connection.url)) {
      this.messageHandlers.set(connection.url, []);
    }

    this.messageHandlers.get(connection.url).push(handler);

    // 구독 해제 함수 반환
    return () => {
      const handlers = this.messageHandlers.get(connection.url);
      const index = handlers.indexOf(handler);
      if (index > -1) {
        handlers.splice(index, 1);
      }
    };
  }

  // WebSocket 연결 해제
  disconnect(connectionId) {
    const connection = this.findConnectionById(connectionId);
    
    if (!connection) {
      return;
    }

    // 재연결 타이머 클리어
    if (connection.reconnectTimer) {
      clearTimeout(connection.reconnectTimer);
    }

    // 하트비트 타이머 클리어
    if (connection.heartbeatTimer) {
      clearInterval(connection.heartbeatTimer);
      connection.heartbeatTimer = null;
    }

    // WebSocket 닫기
    if (connection.ws.readyState === WebSocket.OPEN) {
      connection.ws.close(1000, '클라이언트에서 연결 해제');
    }

    // 리소스 정리
    this.connections.delete(connection.url);
    this.messageHandlers.delete(connection.url);
    this.reconnectAttempts.delete(connection.url);
  }

  // 모든 WebSocket 연결 해제
  disconnectAll() {
    const connectionIds = Array.from(this.connections.values()).map(c => c.id);
    connectionIds.forEach(id => this.disconnect(id));
  }

  // 하트비트 관리 (ping/pong 대체)
  startHeartbeat(url) {
    const connection = this.connections.get(url);
    if (!connection) {
      this.logger.warn('하트비트를 시작할 수 없습니다 - 연결을 찾을 수 없음', { url });
      return;
    }

    this.logger.debug('하트비트 시작됨', { url, interval: this.config.heartbeatInterval });

    connection.heartbeatTimer = setInterval(() => {
      if (connection.status === 'connected') {
        this.sendHeartbeat(url);
      }
    }, this.config.heartbeatInterval);
  }

  sendHeartbeat(url) {
    const connection = this.connections.get(url);
    if (!connection || connection.status !== 'connected') {
      return;
    }

    try {
      connection.lastPing = Date.now();
      const heartbeatMessage = {
        type: 'ping',
        timestamp: connection.lastPing,
        connectionId: connection.id
      };
      
      connection.ws.send(JSON.stringify(heartbeatMessage));
      this.logger.debug('하트비트 전송됨', { url, timestamp: connection.lastPing });
    } catch (error) {
      this.logger.error('하트비트 전송 실패', { url, error: error.message });
      // 하트비트 실패는 연결 문제를 나타냄
      if (connection.ws.readyState !== WebSocket.OPEN) {
        this.logger.warn('하트비트 실패 - 연결이 열려있지 않음', { url, readyState: connection.ws.readyState });
      }
    }
  }

  handlePong(url) {
    const connection = this.connections.get(url);
    if (connection && connection.lastPing) {
      const latency = Date.now() - connection.lastPing;
      this.logger.debug('Pong 수신됨', { url, latency });
      
      // 연결 헬스 메트릭 업데이트
      connection.lastActivity = Date.now();
    }
  }

  // 재연결 로직
  shouldReconnect(url) {
    const attempts = this.reconnectAttempts.get(url) || 0;
    const maxAttempts = this.config.maxReconnectAttempts;
    this.logger.debug('재연결 여부 확인 중', { url, attempts, maxAttempts });
    return attempts < maxAttempts;
  }

  scheduleReconnect(url) {
    const connection = this.connections.get(url);
    if (!connection) {
      this.logger.warn('재연결을 예약할 수 없습니다 - 연결을 찾을 수 없음', { url });
      return;
    }

    const attempts = this.reconnectAttempts.get(url) || 0;
    const delayIndex = Math.min(attempts, this.config.reconnectDelays.length - 1);
    const delay = this.config.reconnectDelays[delayIndex];

    this.logger.info(`재연결 예약 중`, { 
      url, 
      attempt: attempts + 1, 
      delay,
      maxAttempts: this.config.maxReconnectAttempts 
    });

    connection.reconnectTimer = setTimeout(async () => {
      this.reconnectAttempts.set(url, attempts + 1);
      
      try {
        // 원본 파라미터 획득
        const urlObj = new URL(url);
        const params = Object.fromEntries(urlObj.searchParams);
        const endpoint = urlObj.pathname;
        
        this.logger.debug('재연결 시도 중', { url, endpoint, params });
        
        // 재연결 시도
        await this.connect(endpoint, params, connection.handlers);
      } catch (error) {
        this.logger.error('재연결 실패', { url, error: error.message });
        
        // 최대 시도 횟수를 초과하지 않은 경우 다음 재연결 예약
        if (this.shouldReconnect(url)) {
          this.scheduleReconnect(url);
        } else {
          this.logger.error('최대 재연결 시도 횟수 도달', { url });
          this.cleanupConnection(url);
        }
      }
    }, delay);
  }

  // 연결 상태 관리
  notifyConnectionState(url, state, data = null) {
    this.logger.debug('연결 상태 변경됨', { url, state });
    
    const callbacks = this.connectionStateCallbacks.get(url) || [];
    callbacks.forEach(callback => {
      try {
        callback(state, data);
      } catch (error) {
        this.logger.error('연결 상태 콜백 실행 중 오류 발생', { url, error: error.message });
      }
    });
  }

  onConnectionStateChange(connectionId, callback) {
    const connection = this.findConnectionById(connectionId);
    if (!connection) {
      throw new Error(`연결 ${connectionId}를 찾을 수 없습니다`);
    }

    if (!this.connectionStateCallbacks.has(connection.url)) {
      this.connectionStateCallbacks.set(connection.url, []);
    }

    this.connectionStateCallbacks.get(connection.url).push(callback);

    // 구독 해제 함수 반환
    return () => {
      const callbacks = this.connectionStateCallbacks.get(connection.url);
      const index = callbacks.indexOf(callback);
      if (index > -1) {
        callbacks.splice(index, 1);
      }
    };
  }

  // 타이머 관리
  clearConnectionTimers(url) {
    const connection = this.connections.get(url);
    if (!connection) return;

    if (connection.heartbeatTimer) {
      clearInterval(connection.heartbeatTimer);
      connection.heartbeatTimer = null;
    }

    if (connection.reconnectTimer) {
      clearTimeout(connection.reconnectTimer);
      connection.reconnectTimer = null;
    }

    if (connection.connectionTimer) {
      clearTimeout(connection.connectionTimer);
      connection.connectionTimer = null;
    }
  }

  cleanupConnection(url) {
    this.logger.debug('연결 리소스 정리 중', { url });
    
    this.clearConnectionTimers(url);
    this.connections.delete(url);
    this.messageHandlers.delete(url);
    this.reconnectAttempts.delete(url);
    this.connectionStateCallbacks.delete(url);
  }

  // 유틸리티 메서드들
  findConnectionById(connectionId) {
    for (const connection of this.connections.values()) {
      if (connection.id === connectionId) {
        return connection;
      }
    }
    return null;
  }

  generateId() {
    return `ws_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }

  getConnectionStatus(connectionId) {
    const connection = this.findConnectionById(connectionId);
    return connection ? connection.status : 'disconnected';
  }

  getActiveConnections() {
    return Array.from(this.connections.values()).map(conn => ({
      id: conn.id,
      url: conn.url,
      status: conn.status,
      messageCount: conn.messageCount || 0,
      errorCount: conn.errorCount || 0,
      lastActivity: conn.lastActivity,
      connectionTime: conn.connectionStartTime ? Date.now() - conn.connectionStartTime : null
    }));
  }

  getConnectionStats(connectionId) {
    const connection = this.findConnectionById(connectionId);
    if (!connection) {
      return null;
    }

    return {
      id: connection.id,
      url: connection.url,
      status: connection.status,
      messageCount: connection.messageCount || 0,
      errorCount: connection.errorCount || 0,
      lastActivity: connection.lastActivity,
      connectionStartTime: connection.connectionStartTime,
      uptime: connection.connectionStartTime ? Date.now() - connection.connectionStartTime : null,
      reconnectAttempts: this.reconnectAttempts.get(connection.url) || 0,
      readyState: connection.ws ? connection.ws.readyState : null
    };
  }

  // 디버그 유틸리티
  enableDebugLogging() {
    this.config.enableDebugLogging = true;
    this.logger.info('디버그 로깅 활성화됨');
  }

  disableDebugLogging() {
    this.config.enableDebugLogging = false;
    this.logger.info('디버그 로깅 비활성화됨');
  }

  getAllConnectionStats() {
    return {
      totalConnections: this.connections.size,
      connections: this.getActiveConnections(),
      config: this.config
    };
  }

  // 테스트를 위한 강제 재연결 시뮬레이션
  forceReconnect(connectionId) {
    const connection = this.findConnectionById(connectionId);
    if (!connection) {
      throw new Error(`연결 ${connectionId}를 찾을 수 없습니다`);
    }

    this.logger.info('강제 재연결 시도 중', { connectionId, url: connection.url });
    
    // 재연결을 트리거하기 위해 현재 연결 닫기
    if (connection.ws && connection.ws.readyState === WebSocket.OPEN) {
      connection.ws.close(1000, '강제 재연결');
    }
  }
}

// 싱글톤 인스턴스 생성
export const wsService = new WebSocketService();
