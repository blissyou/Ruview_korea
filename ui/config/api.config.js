// WiFi-DensePose UI를 위한 API 설정

// 페이지의 origin으로부터 백엔드 URL을 자동 감지하여, 
// Docker(:3000), 로컬 개발 환경(:8080) 또는 기타 모든 포트에서 UI가 작동하도록 함.
const _origin = (typeof window !== 'undefined' && window.location && window.location.origin)
  ? window.location.origin
  : 'http://localhost:3000';

export const API_CONFIG = {
  BASE_URL: _origin,
  API_VERSION: '/api/v1',
  WS_PREFIX: 'ws://',
  WSS_PREFIX: 'wss://',

  // 목(Mock) 서버 설정 (테스트용으로만 사용)
  MOCK_SERVER: {
    ENABLED: false,  // 백엔드 없이 테스트할 때만 true로 설정
    AUTO_DETECT: false,  // 비활성화됨 — 센싱 탭은 :8765 포트의 자체 WebSocket을 사용함
  },
  
  // API 엔드포인트
  ENDPOINTS: {
    // 루트 및 정보
    ROOT: '/',
    INFO: '/api/v1/info',
    STATUS: '/api/v1/status',
    METRICS: '/api/v1/metrics',
    
    // 헬스(Health)
    HEALTH: {
      SYSTEM: '/health/health',
      READY: '/health/ready',
      LIVE: '/health/live',
      METRICS: '/health/metrics',
      VERSION: '/health/version'
    },
    
    // 포즈(Pose)
    POSE: {
      CURRENT: '/api/v1/pose/current',
      ANALYZE: '/api/v1/pose/analyze',
      ZONE_OCCUPANCY: '/api/v1/pose/zones/{zone_id}/occupancy',
      ZONES_SUMMARY: '/api/v1/pose/zones/summary',
      HISTORICAL: '/api/v1/pose/historical',
      ACTIVITIES: '/api/v1/pose/activities',
      CALIBRATE: '/api/v1/pose/calibrate',
      CALIBRATION_STATUS: '/api/v1/pose/calibration/status',
      STATS: '/api/v1/pose/stats'
    },
    
    // 스트리밍(Streaming)
    STREAM: {
      STATUS: '/api/v1/stream/status',
      START: '/api/v1/stream/start',
      STOP: '/api/v1/stream/stop',
      CLIENTS: '/api/v1/stream/clients',
      DISCONNECT_CLIENT: '/api/v1/stream/clients/{client_id}',
      BROADCAST: '/api/v1/stream/broadcast',
      METRICS: '/api/v1/stream/metrics',
      // WebSocket 엔드포인트
      WS_POSE: '/api/v1/stream/pose',
      WS_EVENTS: '/api/v1/stream/events'
    },
    
    // 개발 모드 전용 (dev 모드에서만 사용)
    DEV: {
      CONFIG: '/api/v1/dev/config',
      RESET: '/api/v1/dev/reset'
    }
  },
  
  // 기본 요청 옵션
  DEFAULT_HEADERS: {
    'Content-Type': 'application/json',
    'Accept': 'application/json'
  },
  
  // 속도 제한 (Rate limiting)
  RATE_LIMITS: {
    REQUESTS_PER_MINUTE: 60,
    BURST_LIMIT: 10
  },
  
  // WebSocket 설정
  WS_CONFIG: {
    RECONNECT_DELAY: 5000,
    MAX_RECONNECT_ATTEMPTS: 5,
    PING_INTERVAL: 30000,
    MESSAGE_TIMEOUT: 10000
  }
};

// API URL 생성을 위한 헬퍼 함수
export function buildApiUrl(endpoint, params = {}) {
  let url = `${API_CONFIG.BASE_URL}${endpoint}`;
  
  // 경로 파라미터({key}) 치환
  Object.keys(params).forEach(key => {
    if (url.includes(`{${key}}`)) {
      url = url.replace(`{${key}}`, params[key]);
      delete params[key];
    }
  });
  
  // 쿼리 파라미터 추가
  const queryParams = new URLSearchParams(params);
  if (queryParams.toString()) {
    url += `?${queryParams.toString()}`;
  }
  
  return url;
}

// WebSocket URL 생성을 위한 헬퍼 함수
export function buildWsUrl(endpoint, params = {}) {
  // 페이지 프로토콜에 맞춰 WebSocket 프로토콜 결정: https → wss, http → ws.
  // 이전 로직은 로컬호스트가 아닌 HTTP에서도 wss://를 강제하여 LAN/Docker 
  // 배포 환경에서 통신이 끊기는 문제가 있었음 (이슈 #272 참고).
  const isSecure = window.location.protocol === 'https:';
  const protocol = isSecure
    ? API_CONFIG.WSS_PREFIX
    : API_CONFIG.WS_PREFIX;

  // 페이지 origin으로부터 호스트를 도출하여 모든 포트(Docker :3000, dev :8080 등)에서 작동하도록 함.
  const host = window.location.host;
  let url = `${protocol}${host}${endpoint}`;
  
  // 쿼리 파라미터 추가
  const queryParams = new URLSearchParams(params);
  if (queryParams.toString()) {
    url += `?${queryParams.toString()}`;
  }
  
  return url;
}
