// 탭 관리자(Tab Manager) 컴포넌트

export class TabManager {
  constructor(containerElement) {
    this.container = containerElement;
    this.tabs = [];
    this.activeTab = null;
    this.tabChangeCallbacks = [];
  }

  // 탭 초기화
  init() {
    // 모든 탭 요소와 콘텐츠 요소 탐색
    this.tabs = Array.from(this.container.querySelectorAll('.nav-tab'));
    this.tabContents = Array.from(this.container.querySelectorAll('.tab-content'));
    
    // 이벤트 리스너 설정
    this.tabs.forEach(tab => {
      tab.addEventListener('click', () => this.switchTab(tab));
    });

    // 활성화된 탭이 없는 경우 첫 번째 탭 활성화
    const activeTab = this.tabs.find(tab => tab.classList.contains('active'));
    if (activeTab) {
      this.activeTab = activeTab.getAttribute('data-tab');
    } else if (this.tabs.length > 0) {
      this.switchTab(this.tabs[0]);
    }
  }

  // 탭 전환
  switchTab(tabElement) {
    const tabId = tabElement.getAttribute('data-tab');
    
    if (tabId === this.activeTab) {
      return;
    }

    // 탭 상태 업데이트
    this.tabs.forEach(tab => {
      tab.classList.toggle('active', tab === tabElement);
    });

    // 콘텐츠 가시성 업데이트
    this.tabContents.forEach(content => {
      content.classList.toggle('active', content.id === tabId);
    });

    // 현재 활성 탭 정보 업데이트
    const previousTab = this.activeTab;
    this.activeTab = tabId;

    // 콜백 함수들에 알림
    this.notifyTabChange(tabId, previousTab);
  }

  // ID를 사용하여 특정 탭으로 전환
  switchToTab(tabId) {
    const tab = this.tabs.find(t => t.getAttribute('data-tab') === tabId);
    if (tab) {
      this.switchTab(tab);
    }
  }

  // 탭 변경 콜백 등록
  onTabChange(callback) {
    this.tabChangeCallbacks.push(callback);
    
    // 구독 해제(unsubscribe) 함수 반환
    return () => {
      const index = this.tabChangeCallbacks.indexOf(callback);
      if (index > -1) {
        this.tabChangeCallbacks.splice(index, 1);
      }
    };
  }

  // 탭 변경 알림 실행
  notifyTabChange(newTab, previousTab) {
    this.tabChangeCallbacks.forEach(callback => {
      try {
        callback(newTab, previousTab);
      } catch (error) {
        console.error('탭 변경 콜백 실행 중 오류 발생:', error);
      }
    });
  }

  // 현재 활성 탭 가져오기
  getActiveTab() {
    return this.activeTab;
  }

  // 탭 활성화/비활성화 설정
  setTabEnabled(tabId, enabled) {
    const tab = this.tabs.find(t => t.getAttribute('data-tab') === tabId);
    if (tab) {
      tab.disabled = !enabled;
      tab.classList.toggle('disabled', !enabled);
    }
  }

  // 탭 표시/숨김 설정
  setTabVisible(tabId, visible) {
    const tab = this.tabs.find(t => t.getAttribute('data-tab') === tabId);
    if (tab) {
      tab.style.display = visible ? '' : 'none';
    }
  }

  // 탭에 배지(badge) 추가
  setTabBadge(tabId, badge) {
    const tab = this.tabs.find(t => t.getAttribute('data-tab') === tabId);
    if (!tab) return;

    // 기존 배지 제거
    const existingBadge = tab.querySelector('.tab-badge');
    if (existingBadge) {
      existingBadge.remove();
    }

    // 새로운 배지가 있으면 추가
    if (badge) {
      const badgeElement = document.createElement('span');
      badgeElement.className = 'tab-badge';
      badgeElement.textContent = badge;
      tab.appendChild(badgeElement);
    }
  }

  // 자원 정리
  dispose() {
    this.tabs.forEach(tab => {
      tab.removeEventListener('click', this.switchTab);
    });
    this.tabChangeCallbacks = [];
  }
}
