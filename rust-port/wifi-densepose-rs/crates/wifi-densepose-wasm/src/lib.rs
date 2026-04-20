//! WiFi-DensePose WebAssembly 바인딩 모듈
//!
//! 이 크레이트(crate)는 WiFi-DensePose 기술을 사용하는 브라우저 기반 
//! 애플리케이션을 위한 WebAssembly 바인딩을 제공합니다. 다음을 포함합니다:
//!
//! - **mat**: 브라우저 통합을 위한 WiFi-Mat 재난 대응 대시보드 모듈
//!
//! # 기능 플래그 (Features)
//!
//! - `mat` - WiFi-Mat 재난 감지 WASM 바인딩 활성화
//! - `console_error_panic_hook` - 브라우저 콘솔에서 더 나은 패닉(panic) 메시지 제공
//!
//! # WASM 빌드 방법
//!
//! ```bash
//! # wasm-pack으로 빌드
//! wasm-pack build --target web --features mat
//!
//! # 또는 cargo로 빌드
//! cargo build --target wasm32-unknown-unknown --features mat
//! ```
//!
//! # 사용 예제 (JavaScript)
//!
//! ```javascript
//! import init, { MatDashboard, initLogging } from './wifi_densepose_wasm.js';
//!
//! async function main() {
//!     await init();
//!     initLogging('info');
//!
//!     const dashboard = new MatDashboard();
//!
//!     // 재난 이벤트 생성
//!     const eventId = dashboard.createEvent('earthquake', 37.7749, -122.4194, 'Bay Area Earthquake');
//!
//!     // 스캔 구역 추가
//!     dashboard.addRectangleZone('Building A', 50, 50, 200, 150);
//!     dashboard.addCircleZone('Search Area B', 400, 200, 80);
//!
//!     // 이벤트 구독
//!     dashboard.onSurvivorDetected((survivor) => {
//!         console.log('생존자 감지됨:', survivor);
//!         updateUI(survivor);
//!     });
//!
//!     dashboard.onAlertGenerated((alert) => {
//!         showNotification(alert);
//!     });
//!
//!     // 캔버스에 렌더링
//!     const canvas = document.getElementById('map');
//!     const ctx = canvas.getContext('2d');
//!
//!     function render() {
//!         ctx.clearRect(0, 0, canvas.width, canvas.height);
//!         dashboard.renderZones(ctx);
//!         dashboard.renderSurvivors(ctx);
//!         requestAnimationFrame(render);
//!     }
//!     render();
//! }
//!
//! main();
//! ```

use wasm_bindgen::prelude::*;

// 재난 대응 대시보드를 위한 WiFi-Mat 모듈
pub mod mat;
pub use mat::*;

/// WASM 모듈을 초기화합니다.
/// 다른 함수를 사용하기 전, 시작 시 한 번만 호출하십시오.
#[wasm_bindgen(start)]
pub fn init() {
    // 브라우저 콘솔에서 더 나은 에러 메시지를 위해 패닉 훅 설정
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

/// 지정된 레벨로 로깅(logging)을 초기화합니다.
///
/// @param {string} level - 로그 레벨: "trace", "debug", "info", "warn", "error"
#[wasm_bindgen(js_name = initLogging)]
pub fn init_logging(level: &str) {
    let log_level = match level.to_lowercase().as_str() {
        "trace" => log::Level::Trace,
        "debug" => log::Level::Debug,
        "info" => log::Level::Info,
        "warn" => log::Level::Warn,
        "error" => log::Level::Error,
        _ => log::Level::Info,
    };

    let _ = wasm_logger::init(wasm_logger::Config::new(log_level));
    log::info!("WiFi-DensePose WASM이 로깅 레벨 {}로 초기화되었습니다.", level);
}

/// 라이브러리 버전을 가져옵니다.
///
/// @returns {string} 버전 문자열
#[wasm_bindgen(js_name = getVersion)]
pub fn get_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// MAT 기능이 활성화되어 있는지 확인합니다.
///
/// @returns {boolean} MAT 모듈 사용 가능 시 true
#[wasm_bindgen(js_name = isMatEnabled)]
pub fn is_mat_enabled() -> bool {
    true
}

/// 현재 타임스탬프를 밀리초 단위로 가져옵니다 (성능 측정용).
///
/// @returns {number} 밀리초 단위 타임스탬프
#[wasm_bindgen(js_name = getTimestamp)]
pub fn get_timestamp() -> f64 {
    let window = web_sys::window().expect("전역 window 객체가 없습니다");
    let performance = window.performance().expect("performance 객체가 없습니다");
    performance.now()
}

// 외부에서 쉽게 접근할 수 있도록 mat 모듈의 모든 공개 타입을 재내보내기 함
pub mod types {
    pub use super::mat::{
        JsAlert, JsAlertPriority, JsDashboardStats, JsDisasterType, JsScanZone, JsSurvivor,
        JsTriageStatus, JsZoneStatus,
    };
}
