// WiFi-DensePose UI를 위한 API 서비스

import { API_CONFIG, buildApiUrl } from '../config/api.config.js';
import { backendDetector } from '../utils/backend-detector.js';

export class ApiService {
  constructor() {
    this.authToken = null;
    this.requestInterceptors = [];
    this.responseInterceptors = [];
  }

  // 인증 토큰 설정
  setAuthToken(token) {
    this.authToken = token;
  }

  // 요청 인터셉터 추가
  addRequestInterceptor(interceptor) {
    this.requestInterceptors.push(interceptor);
  }

  // 응답 인터셉터 추가
  addResponseInterceptor(interceptor) {
    this.responseInterceptors.push(interceptor);
  }

  // 요청 헤더 생성
  getHeaders(customHeaders = {}) {
    const headers = {
      ...API_CONFIG.DEFAULT_HEADERS,
      ...customHeaders
    };

    if (this.authToken) {
      headers['Authorization'] = `Bearer ${this.authToken}`;
    }

    return headers;
  }

  // 인터셉터를 통해 요청 프로세싱
  async processRequest(url, options) {
    let processedUrl = url;
    let processedOptions = options;

    for (const interceptor of this.requestInterceptors) {
      const result = await interceptor(processedUrl, processedOptions);
      processedUrl = result.url || processedUrl;
      processedOptions = result.options || processedOptions;
    }

    return { url: processedUrl, options: processedOptions };
  }

  // 인터셉터를 통해 응답 프로세싱
  async processResponse(response, url) {
    let processedResponse = response;

    for (const interceptor of this.responseInterceptors) {
      processedResponse = await interceptor(processedResponse, url);
    }

    return processedResponse;
  }

  // 범용 요청 메서드
  async request(url, options = {}) {
    try {
      // 인터셉터를 통해 요청 처리
      const processed = await this.processRequest(url, options);

      // 올바른 베이스 URL 결정 (실제 백엔드 vs 목 서버)
      let finalUrl = processed.url;
      if (processed.url.startsWith(API_CONFIG.BASE_URL)) {
        const baseUrl = await backendDetector.getBaseUrl();
        finalUrl = processed.url.replace(API_CONFIG.BASE_URL, baseUrl);
      }
      
      // 요청 실행
      const response = await fetch(finalUrl, {
        ...processed.options,
        headers: this.getHeaders(processed.options.headers)
      });

      // 인터셉터를 통해 응답 처리
      const processedResponse = await this.processResponse(response, url);

      // 에러 처리
      if (!processedResponse.ok) {
        const error = await processedResponse.json().catch(() => ({
          message: `HTTP ${processedResponse.status}: ${processedResponse.statusText}`
        }));
        throw new Error(error.message || error.detail || '요청 실패');
      }

      // JSON 응답 파싱
      const data = await processedResponse.json().catch(() => null);
      return data;

    } catch (error) {
      // 연결 거부(DensePose API가 꺼져 있는 경우 등)가 아닌 경우에만 로깅
      if (error.message && !error.message.includes('Failed to fetch')) {
        console.error('API 요청 에러:', error);
      }
      throw error;
    }
  }

  // GET 요청
  async get(endpoint, params = {}, options = {}) {
    const url = buildApiUrl(endpoint, params);
    return this.request(url, {
      method: 'GET',
      ...options
    });
  }

  // POST 요청
  async post(endpoint, data = {}, options = {}) {
    const url = buildApiUrl(endpoint);
    return this.request(url, {
      method: 'POST',
      body: JSON.stringify(data),
      ...options
    });
  }

  // PUT 요청
  async put(endpoint, data = {}, options = {}) {
    const url = buildApiUrl(endpoint);
    return this.request(url, {
      method: 'PUT',
      body: JSON.stringify(data),
      ...options
    });
  }

  // DELETE 요청
  async delete(endpoint, options = {}) {
    const url = buildApiUrl(endpoint);
    return this.request(url, {
      method: 'DELETE',
      ...options
    });
  }
}

// 싱글톤 인스턴스 생성
export const apiService = new ApiService();
