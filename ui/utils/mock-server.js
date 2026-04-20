// WiFi DensePose UI 테스트를 위한 목(Mock) 서버

export class MockServer {
  constructor() {
    this.endpoints = new Map();
    this.websockets = new Set();
    this.isRunning = false;
    this.setupDefaultEndpoints();
  }

  // 기본 목 엔드포인트 설정
  setupDefaultEndpoints() {
    // 헬스(Health) 관련 엔드포인트
    this.addEndpoint('GET', '/health/health', () => ({
      status: 'healthy',
      timestamp: new Date().toISOString(),
      components: {
        pose: { status: 'healthy', message: '포즈 감지 서비스 작동 중' },
        hardware: { status: 'healthy', message: '하드웨어 연결됨' },
        stream: { status: 'healthy', message: '스트리밍 서비스 활성화됨' }
      },
      system_metrics: {
        cpu: { percent: Math.random() * 30 + 10 },
        memory: { percent: Math.random() * 40 + 20 },
        disk: { percent: Math.random() * 20 + 5 }
      }
    }));

    this.addEndpoint('GET', '/health/ready', () => ({
      status: 'ready',
      checks: {
        database: 'ready',
        hardware: 'ready',
        inference: 'ready'
      }
    }));

    this.addEndpoint('GET', '/health/live', () => ({
      status: 'alive',
      timestamp: new Date().toISOString()
    }));

    this.addEndpoint('GET', '/health/version', () => ({
      name: 'WiFi-DensePose API',
      version: '1.0.0',
      environment: 'development',
      build: '2025-01-07-dev'
    }));

    // API 정보 관련 엔드포인트
    this.addEndpoint('GET', '/', () => ({
      name: 'WiFi-DensePose API',
      version: '1.0.0',
      environment: 'development',
      features: {
        pose_estimation: true,
        streaming: true,
        authentication: false,
        rate_limiting: true,
        metrics: true
      },
      endpoints: [
        '/health',
        '/api/v1/pose',
        '/api/v1/stream'
      ]
    }));

    this.addEndpoint('GET', '/api/v1/info', () => ({
      name: 'WiFi-DensePose API',
      version: '1.0.0',
      environment: 'development',
      zones: ['zone1', 'zone2', 'living-room'],
      routers: ['router-001', 'router-002'],
      features: {
        pose_estimation: true,
        streaming: true,
        multi_zone: true,
        real_time: true
      },
      rate_limits: {
        requests_per_minute: 60,
        burst: 10
      }
    }));

    this.addEndpoint('GET', '/api/v1/status', () => ({
      services: {
        api: 'running',
        hardware: 'connected',
        inference: 'ready',
        streaming: Math.random() > 0.5 ? 'active' : 'idle'
      },
      streaming: {
        active_connections: Math.floor(Math.random() * 5),
        total_messages: Math.floor(Math.random() * 1000),
        uptime: Math.floor(Date.now() / 1000) - 1800
      }
    }));

    // 포즈 관련 엔드포인트
    this.addEndpoint('GET', '/api/v1/pose/current', () => {
      const personCount = Math.floor(Math.random() * 3);
      return {
        timestamp: new Date().toISOString(),
        persons: this.generateMockPersons(personCount),
        processing_time: Math.random() * 20 + 5,
        zone_id: 'living-room',
        total_detections: Math.floor(Math.random() * 10000)
      };
    });

    this.addEndpoint('GET', '/api/v1/pose/zones/summary', () => ({
      zones: {
        'zone_1': Math.floor(Math.random() * 2),
        'zone_2': Math.floor(Math.random() * 2),
        'zone_3': Math.floor(Math.random() * 2),
        'zone_4': Math.floor(Math.random() * 2)
      }
    }));

    this.addEndpoint('GET', '/api/v1/pose/stats', () => ({
      total_detections: Math.floor(Math.random() * 10000),
      average_confidence: Math.random() * 0.4 + 0.6,
      peak_persons: Math.floor(Math.random() * 5) + 1,
      hours_analyzed: 24
    }));

    // 스트림 관련 엔드포인트
    this.addEndpoint('GET', '/api/v1/stream/status', () => ({
      is_active: Math.random() > 0.3,
      connected_clients: Math.floor(Math.random() * 10),
      messages_sent: Math.floor(Math.random() * 5000),
      uptime: Math.floor(Date.now() / 1000) - 900
    }));

    this.addEndpoint('POST', '/api/v1/stream/start', () => ({
      message: 'Streaming started',
      status: 'active'
    }));

    this.addEndpoint('POST', '/api/v1/stream/stop', () => ({
      message: 'Streaming stopped',
      status: 'inactive'
    }));
  }

  // 가짜 인원 데이터 생성
  generateMockPersons(count) {
    const persons = [];
    for (let i = 0; i < count; i++) {
      persons.push({
        person_id: `person_${i}`,
        confidence: Math.random() * 0.3 + 0.7,
        bbox: {
          x: Math.random() * 400,
          y: Math.random() * 300,
          width: Math.random() * 100 + 50,
          height: Math.random() * 150 + 100
        },
        keypoints: this.generateMockKeypoints(),
        zone_id: `zone${Math.floor(Math.random() * 3) + 1}`
      });
    }
    return persons;
  }

  // 가짜 키포인트 생성 (COCO 형식)
  generateMockKeypoints() {
    const keypoints = [];
    // 대략적인 인체 포즈 모양으로 키포인트 생성
    const centerX = Math.random() * 600 + 100;
    const centerY = Math.random() * 400 + 100;
    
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
    
    for (let i = 0; i < 17; i++) {
      keypoints.push({
        x: centerX + offsets[i][0] + (Math.random() - 0.5) * 10,
        y: centerY + offsets[i][1] + (Math.random() - 0.5) * 10,
        confidence: Math.random() * 0.3 + 0.7
      });
    }
    return keypoints;
  }

  // 목 엔드포인트 추가
  addEndpoint(method, path, handler) {
    const key = `${method.toUpperCase()} ${path}`;
    this.endpoints.set(key, handler);
  }

  // 목 서버 시작
  start() {
    if (this.isRunning) return;
    
    this.isRunning = true;
    this.interceptFetch();
    this.interceptWebSocket();
    console.log('목(Mock) 서버가 시작되었습니다');
  }

  // 목 서버 중단
  stop() {
    if (!this.isRunning) return;
    
    this.isRunning = false;
    this.restoreFetch();
    this.restoreWebSocket();
    console.log('목(Mock) 서버가 중단되었습니다');
  }

  // fetch 요청 가로채기
  interceptFetch() {
    this.originalFetch = window.fetch;
    
    window.fetch = async (url, options = {}) => {
      if (!this.isRunning) {
        return this.originalFetch(url, options);
      }

      const method = options.method || 'GET';
      const path = new URL(url, window.location.origin).pathname;
      const key = `${method.toUpperCase()} ${path}`;
      
      if (this.endpoints.has(key)) {
        const handler = this.endpoints.get(key);
        const delay = Math.random() * 100 + 50; // 네트워크 지연 시뮬레이션
        
        await new Promise(resolve => setTimeout(resolve, delay));
        
        try {
          const data = handler(options);
          return new Response(JSON.stringify(data), {
            status: 200,
            headers: { 'Content-Type': 'application/json' }
          });
        } catch (error) {
          return new Response(JSON.stringify({ error: error.message }), {
            status: 500,
            headers: { 'Content-Type': 'application/json' }
          });
        }
      }
      
      // 목 엔드포인트가 없는 경우 원래의 fetch로 폴백
      return this.originalFetch(url, options);
    };
  }

  // 원본 fetch 복구
  restoreFetch() {
    if (this.originalFetch) {
      window.fetch = this.originalFetch;
    }
  }

  // WebSocket 연결 가로채기
  interceptWebSocket() {
    this.originalWebSocket = window.WebSocket;
    
    window.WebSocket = class MockWebSocket extends EventTarget {
      constructor(url, protocols) {
        super();
        this.url = url;
        this.protocols = protocols;
        this.readyState = WebSocket.CONNECTING;
        this.bufferedAmount = 0;
        
        // 연결 시뮬레이션
        setTimeout(() => {
          this.readyState = WebSocket.OPEN;
          this.dispatchEvent(new Event('open'));
          
          // 가짜 데이터 전송 시작
          this.startMockData();
        }, 100);
      }
      
      send(data) {
        if (this.readyState !== WebSocket.OPEN) {
          throw new Error('WebSocket이 열려있지 않습니다');
        }
        
        // 에코 응답 또는 특정 명령 처리
        try {
          const message = JSON.parse(data);
          if (message.type === 'ping') {
            setTimeout(() => {
              this.dispatchEvent(new MessageEvent('message', {
                data: JSON.stringify({ type: 'pong' })
              }));
            }, 10);
          }
        } catch (e) {
          // JSON이 아니면 무시
        }
      }
      
      close(code = 1000, reason = '') {
        this.readyState = WebSocket.CLOSING;
        setTimeout(() => {
          this.readyState = WebSocket.CLOSED;
          this.dispatchEvent(new CloseEvent('close', { code, reason, wasClean: true }));
        }, 50);
      }
      
      startMockData() {
        // 연결 수립 메시지 전송
        setTimeout(() => {
          this.dispatchEvent(new MessageEvent('message', {
            data: JSON.stringify({
              type: 'connection_established',
              payload: { client_id: 'mock-client-123' }
            })
          }));
        }, 50);
        
        // 포즈 스트림인 경우 주기적으로 포즈 데이터 전송
        if (this.url.includes('/stream/pose')) {
          this.poseInterval = setInterval(() => {
            if (this.readyState === WebSocket.OPEN) {
              const personCount = Math.floor(Math.random() * 3);
              const persons = mockServer.generateMockPersons(personCount);
              
              // 백엔드 형식을 정확히 따름
              this.dispatchEvent(new MessageEvent('message', {
                data: JSON.stringify({
                  type: 'pose_data',
                  timestamp: new Date().toISOString(),
                  zone_id: 'zone_1',
                  data: {
                    pose: {
                      persons: persons
                    },
                    confidence: Math.random() * 0.3 + 0.7,
                    activity: Math.random() > 0.5 ? 'standing' : 'walking'
                  },
                  metadata: {
                    frame_id: `frame_${Date.now()}`,
                    processing_time_ms: Math.random() * 20 + 5
                  }
                })
              }));
            }
          }, 1000);
        }
        
        // 이벤트 스트림인 경우 주기적으로 이벤트 전송
        if (this.url.includes('/stream/events')) {
          this.eventInterval = setInterval(() => {
            if (this.readyState === WebSocket.OPEN && Math.random() > 0.7) {
              this.dispatchEvent(new MessageEvent('message', {
                data: JSON.stringify({
                  type: 'system_event',
                  payload: {
                    event_type: 'zone_entry',
                    zone_id: 'zone1',
                    person_id: 'person_0',
                    timestamp: new Date().toISOString()
                  }
                })
              }));
            }
          }, 2000);
        }
      }
    };
    
    // 정적 속성 복사
    window.WebSocket.CONNECTING = 0;
    window.WebSocket.OPEN = 1;
    window.WebSocket.CLOSING = 2;
    window.WebSocket.CLOSED = 3;
  }

  // 원본 WebSocket 복구
  restoreWebSocket() {
    if (this.originalWebSocket) {
      window.WebSocket = this.originalWebSocket;
    }
  }

  // 커스텀 응답 추가
  addCustomResponse(method, path, response) {
    this.addEndpoint(method, path, () => response);
  }

  // 서버 에러 시뮬레이션
  simulateError(method, path, status = 500, message = 'Internal Server Error') {
    this.addEndpoint(method, path, () => {
      throw new Error(message);
    });
  }

  // 느린 응답 시뮬레이션
  addSlowEndpoint(method, path, handler, delay = 2000) {
    this.addEndpoint(method, path, async (...args) => {
      await new Promise(resolve => setTimeout(resolve, delay));
      return handler(...args);
    });
  }
}

// 목 서버 인스턴스 생성 및 내보내기
export const mockServer = new MockServer();
