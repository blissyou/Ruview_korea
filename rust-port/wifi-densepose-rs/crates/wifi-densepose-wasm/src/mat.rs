//! 브라우저 기반 재난 대응 대시보드를 위한 WiFi-Mat WASM 바인딩 모듈.
//!
//! 이 모듈은 JavaScript에서 호출 가능한 다음 기능들을 제공합니다:
//! - 재난 이벤트 생성 및 관리
//! - 캔버스 좌표를 이용한 스캔 구역(Scan zone) 추가/제거
//! - 위치 정보가 포함된 생존자 목록 조회
//! - 콜백을 통한 실시간 업데이트 구독
//!
//! # 사용 예제 (JavaScript)
//!
//! ```javascript
//! import init, { MatDashboard } from './wifi_densepose_wasm.js';
//!
//! async function main() {
//!     await init();
//!
//!     const dashboard = MatDashboard.new();
//!
//!     // 재난 이벤트 생성
//!     const eventId = dashboard.createEvent('earthquake', 37.7749, -122.4194, 'Bay Area Earthquake');
//!
//!     // 스캔 구역 추가
//!     dashboard.addRectangleZone('Zone A', 0, 0, 100, 80);
//!     dashboard.addCircleZone('Zone B', 200, 150, 50);
//!
//!     // 업데이트 구독
//!     dashboard.onSurvivorDetected((survivor) => {
//!         console.log('생존자 감지됨:', survivor);
//!     });
//!
//!     dashboard.onAlertGenerated((alert) => {
//!         console.log('경고:', alert);
//!     });
//! }
//! ```

use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

// ============================================================================
// TypeScript 타입 정의 (JSDoc 스타일 주석을 통해 노출됨)
// ============================================================================

/// JavaScript와 호환되는 재난 유형 열거형
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsDisasterType {
    BuildingCollapse = 0,
    Earthquake = 1,
    Landslide = 2,
    Avalanche = 3,
    Flood = 4,
    MineCollapse = 5,
    Industrial = 6,
    TunnelCollapse = 7,
    Unknown = 8,
}

impl Default for JsDisasterType {
    fn default() -> Self {
        Self::Unknown
    }
}

/// JavaScript와 호환되는 트리아지(Triage, 부상 분류) 상태
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsTriageStatus {
    /// 긴급 (빨강) - 생명 위급
    Immediate = 0,
    /// 응급 (노랑) - 심각하지만 안정적
    Delayed = 1,
    /// 비응급 (초록) - 경상
    Minor = 2,
    /// 사망 (검정)
    Deceased = 3,
    /// 알 수 없음
    Unknown = 4,
}

impl JsTriageStatus {
    /// 이 트리아지 상태에 해당하는 CSS 색상 코드 반환
    pub fn color(&self) -> &'static str {
        match self {
            JsTriageStatus::Immediate => "#ff0000",
            JsTriageStatus::Delayed => "#ffcc00",
            JsTriageStatus::Minor => "#00cc00",
            JsTriageStatus::Deceased => "#333333",
            JsTriageStatus::Unknown => "#999999",
        }
    }

    /// 우선순위 반환 (1 = 최고 높음)
    pub fn priority(&self) -> u8 {
        match self {
            JsTriageStatus::Immediate => 1,
            JsTriageStatus::Delayed => 2,
            JsTriageStatus::Minor => 3,
            JsTriageStatus::Deceased => 4,
            JsTriageStatus::Unknown => 5,
        }
    }
}

/// JavaScript와 호환되는 구역 상태
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsZoneStatus {
    Active = 0,
    Paused = 1,
    Complete = 2,
    Inaccessible = 3,
}

/// JavaScript와 호환되는 경고 우선순위
#[wasm_bindgen]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsAlertPriority {
    Critical = 0,
    High = 1,
    Medium = 2,
    Low = 3,
}

// ============================================================================
// JavaScript 호환 데이터 구조체
// ============================================================================

/// JavaScript에서 사용하기 위한 생존자 데이터 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
#[wasm_bindgen(getter_with_clone)]
pub struct JsSurvivor {
    /// 고유 식별자
    pub id: String,
    /// 감지된 구역 ID
    pub zone_id: String,
    /// 캔버스 상의 X 좌표 (픽셀)
    pub x: f64,
    /// 캔버스 상의 Y 좌표 (픽셀)
    pub y: f64,
    /// 미터 단위의 추정 깊이 (음수 = 매몰됨)
    pub depth: f64,
    /// 트리아지 상태 (0=긴급, 1=응급, 2=비응급, 3=사망, 4=미확인)
    pub triage_status: u8,
    /// 렌더링용 트리아지 색상
    pub triage_color: String,
    /// 감지 신뢰도 (0.0-1.0)
    pub confidence: f64,
    /// 분당 호흡수 (BPM), 감지되지 않은 경우 -1
    pub breathing_rate: f64,
    /// 분당 심박수 (BPM), 감지되지 않은 경우 -1
    pub heart_rate: f64,
    /// 최초 감지 타임스탬프 (ISO 8601)
    pub first_detected: String,
    /// 마지막 업데이트 타임스탬프 (ISO 8601)
    pub last_updated: String,
    /// 생존자 상태 악화 여부
    pub is_deteriorating: bool,
}

#[wasm_bindgen]
impl JsSurvivor {
    /// 트리아지 상태를 열거형으로 반환
    #[wasm_bindgen(getter)]
    pub fn triage(&self) -> JsTriageStatus {
        match self.triage_status {
            0 => JsTriageStatus::Immediate,
            1 => JsTriageStatus::Delayed,
            2 => JsTriageStatus::Minor,
            3 => JsTriageStatus::Deceased,
            _ => JsTriageStatus::Unknown,
        }
    }

    /// 긴급한 처치가 필요한 생존자인지 확인
    #[wasm_bindgen]
    pub fn is_urgent(&self) -> bool {
        self.triage_status <= 1
    }
}

/// JavaScript에서 사용하기 위한 스캔 구역 데이터 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
#[wasm_bindgen(getter_with_clone)]
pub struct JsScanZone {
    /// 고유 식별자
    pub id: String,
    /// 읽기 쉬운 이름
    pub name: String,
    /// 구역 유형: "rectangle", "circle", "polygon"
    pub zone_type: String,
    /// 상태 (0=활성, 1=일시정지, 2=완료, 3=접근불가)
    pub status: u8,
    /// 완료된 스캔 횟수
    pub scan_count: u32,
    /// 이 구역 내에서 감지된 횟수
    pub detection_count: u32,
    /// JSON 문자열 형태의 구역 경계 정보
    pub bounds_json: String,
}

/// JavaScript에서 사용하기 위한 경고 데이터 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
#[wasm_bindgen(getter_with_clone)]
pub struct JsAlert {
    /// 고유 식별자
    pub id: String,
    /// 관련 생존자 ID
    pub survivor_id: String,
    /// 우선순위 (0=심각, 1=높음, 2=중간, 3=낮음)
    pub priority: u8,
    /// 경고 제목
    pub title: String,
    /// 경고 메시지
    pub message: String,
    /// 권장 조치
    pub recommended_action: String,
    /// 생존자의 트리아지 상태
    pub triage_status: u8,
    /// 위치 X (캔버스 픽셀)
    pub location_x: f64,
    /// 위치 Y (캔버스 픽셀)
    pub location_y: f64,
    /// 생성 타임스탬프 (ISO 8601)
    pub created_at: String,
    /// 렌더링용 우선순위 색상
    pub priority_color: String,
}

/// 대시보드 통계 정보 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
#[wasm_bindgen(getter_with_clone)]
pub struct JsDashboardStats {
    /// 총 감지된 생존자 수
    pub total_survivors: u32,
    /// '긴급' 상태 인원수
    pub immediate_count: u32,
    /// '응급' 상태 인원수
    pub delayed_count: u32,
    /// '비응급' 상태 인원수
    pub minor_count: u32,
    /// '사망' 상태 인원수
    pub deceased_count: u32,
    /// '미확인' 상태 인원수
    pub unknown_count: u32,
    /// 총 활성 구역 수
    pub active_zones: u32,
    /// 수행된 총 스캔 횟수
    pub total_scans: u32,
    /// 활성 경고 수
    pub active_alerts: u32,
    /// 이벤트 경과 시간 (초)
    pub elapsed_seconds: f64,
}

// ============================================================================
// 내부 상태 관리
// ============================================================================

/// 내부 생존자 상태 정보
#[derive(Debug, Clone)]
struct InternalSurvivor {
    id: Uuid,
    zone_id: Uuid,
    x: f64,
    y: f64,
    depth: f64,
    triage_status: JsTriageStatus,
    confidence: f64,
    breathing_rate: Option<f64>,
    heart_rate: Option<f64>,
    first_detected: chrono::DateTime<chrono::Utc>,
    last_updated: chrono::DateTime<chrono::Utc>,
    is_deteriorating: bool,
    alert_sent: bool,
}

impl InternalSurvivor {
    fn to_js(&self) -> JsSurvivor {
        JsSurvivor {
            id: self.id.to_string(),
            zone_id: self.zone_id.to_string(),
            x: self.x,
            y: self.y,
            depth: self.depth,
            triage_status: self.triage_status as u8,
            triage_color: self.triage_status.color().to_string(),
            confidence: self.confidence,
            breathing_rate: self.breathing_rate.unwrap_or(-1.0),
            heart_rate: self.heart_rate.unwrap_or(-1.0),
            first_detected: self.first_detected.to_rfc3339(),
            last_updated: self.last_updated.to_rfc3339(),
            is_deteriorating: self.is_deteriorating,
        }
    }
}

/// 구역 경계 변체(variants)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
enum ZoneBounds {
    Rectangle {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    Circle {
        center_x: f64,
        center_y: f64,
        radius: f64,
    },
    Polygon {
        vertices: Vec<(f64, f64)>,
    },
}

/// 내부 구역 상태 정보
#[derive(Debug, Clone)]
struct InternalZone {
    id: Uuid,
    name: String,
    bounds: ZoneBounds,
    status: JsZoneStatus,
    scan_count: u32,
    detection_count: u32,
}

impl InternalZone {
    fn to_js(&self) -> JsScanZone {
        let zone_type = match &self.bounds {
            ZoneBounds::Rectangle { .. } => "rectangle",
            ZoneBounds::Circle { .. } => "circle",
            ZoneBounds::Polygon { .. } => "polygon",
        };

        JsScanZone {
            id: self.id.to_string(),
            name: self.name.clone(),
            zone_type: zone_type.to_string(),
            status: self.status as u8,
            scan_count: self.scan_count,
            detection_count: self.detection_count,
            bounds_json: serde_json::to_string(&self.bounds).unwrap_or_default(),
        }
    }

    fn contains_point(&self, x: f64, y: f64) -> bool {
        match &self.bounds {
            ZoneBounds::Rectangle {
                x: rx,
                y: ry,
                width,
                height,
            } => x >= *rx && x <= rx + width && y >= *ry && y <= ry + height,
            ZoneBounds::Circle {
                center_x,
                center_y,
                radius,
            } => {
                let dx = x - center_x;
                let dy = y - center_y;
                (dx * dx + dy * dy).sqrt() <= *radius
            }
            ZoneBounds::Polygon { vertices } => {
                if vertices.len() < 3 {
                    return false;
                }
                // 광선 투사(Ray casting) 알고리즘 사용
                let mut inside = false;
                let n = vertices.len();
                let mut j = n - 1;
                for i in 0..n {
                    let (xi, yi) = vertices[i];
                    let (xj, yj) = vertices[j];
                    if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
                        inside = !inside;
                    }
                    j = i;
                }
                inside
            }
        }
    }
}

/// 내부 경고 상태 정보
#[derive(Debug, Clone)]
struct InternalAlert {
    id: Uuid,
    survivor_id: Uuid,
    priority: JsAlertPriority,
    title: String,
    message: String,
    recommended_action: String,
    triage_status: JsTriageStatus,
    location_x: f64,
    location_y: f64,
    created_at: chrono::DateTime<chrono::Utc>,
    acknowledged: bool,
}

impl InternalAlert {
    fn to_js(&self) -> JsAlert {
        let priority_color = match self.priority {
            JsAlertPriority::Critical => "#ff0000",
            JsAlertPriority::High => "#ff6600",
            JsAlertPriority::Medium => "#ffcc00",
            JsAlertPriority::Low => "#0066ff",
        };

        JsAlert {
            id: self.id.to_string(),
            survivor_id: self.survivor_id.to_string(),
            priority: self.priority as u8,
            title: self.title.clone(),
            message: self.message.clone(),
            recommended_action: self.recommended_action.clone(),
            triage_status: self.triage_status as u8,
            location_x: self.location_x,
            location_y: self.location_y,
            created_at: self.created_at.to_rfc3339(),
            priority_color: priority_color.to_string(),
        }
    }
}

/// 대시보드 내부 상태 구조체
struct DashboardState {
    event_id: Option<Uuid>,
    disaster_type: JsDisasterType,
    event_start: Option<chrono::DateTime<chrono::Utc>>,
    location: (f64, f64),
    description: String,
    zones: HashMap<Uuid, InternalZone>,
    survivors: HashMap<Uuid, InternalSurvivor>,
    alerts: HashMap<Uuid, InternalAlert>,
    // 콜백 함수들
    on_survivor_detected: Option<js_sys::Function>,
    on_survivor_updated: Option<js_sys::Function>,
    on_alert_generated: Option<js_sys::Function>,
    on_zone_updated: Option<js_sys::Function>,
}

impl Default for DashboardState {
    fn default() -> Self {
        Self {
            event_id: None,
            disaster_type: JsDisasterType::Unknown,
            event_start: None,
            location: (0.0, 0.0),
            description: String::new(),
            zones: HashMap::new(),
            survivors: HashMap::new(),
            alerts: HashMap::new(),
            on_survivor_detected: None,
            on_survivor_updated: None,
            on_alert_generated: None,
            on_zone_updated: None,
        }
    }
}

// ============================================================================
// 메인 대시보드 클래스
// ============================================================================

/// 브라우저 통합을 위한 WiFi-Mat 재난 대응 대시보드.
///
/// 이 클래스는 웹 브라우저에서 구역 관리, 생존자 추적, 
/// 실시간 경고 알림 등 재난 대응 작업을 관리하기 위한 전체 인터페이스를 제공합니다.
#[wasm_bindgen]
pub struct MatDashboard {
    state: Rc<RefCell<DashboardState>>,
}

#[wasm_bindgen]
impl MatDashboard {
    /// 새로운 MatDashboard 인스턴스를 생성합니다.
    ///
    /// @returns {MatDashboard} 새로운 대시보드 인스턴스
    #[wasm_bindgen(constructor)]
    pub fn new() -> MatDashboard {
        // 더 나은 에러 메시지를 위해 패닉 훅 초기화
        #[cfg(feature = "console_error_panic_hook")]
        console_error_panic_hook::set_once();

        MatDashboard {
            state: Rc::new(RefCell::new(DashboardState::default())),
        }
    }

    // ========================================================================
    // 이벤트 관리
    // ========================================================================

    /// 새로운 재난 이벤트를 생성합니다.
    ///
    /// @param {string} disaster_type - 유형: "earthquake", "building_collapse" 등
    /// @param {number} latitude - 이벤트 발생 위도
    /// @param {number} longitude - 이벤트 발생 경도
    /// @param {string} description - 이벤트 설명
    /// @returns {string} 이벤트 ID
    #[wasm_bindgen(js_name = createEvent)]
    pub fn create_event(
        &self,
        disaster_type: &str,
        latitude: f64,
        longitude: f64,
        description: &str,
    ) -> String {
        let mut state = self.state.borrow_mut();

        let dtype = match disaster_type.to_lowercase().as_str() {
            "earthquake" => JsDisasterType::Earthquake,
            "building_collapse" | "buildingcollapse" => JsDisasterType::BuildingCollapse,
            "landslide" => JsDisasterType::Landslide,
            "avalanche" => JsDisasterType::Avalanche,
            "flood" => JsDisasterType::Flood,
            "mine_collapse" | "minecollapse" => JsDisasterType::MineCollapse,
            "industrial" => JsDisasterType::Industrial,
            "tunnel_collapse" | "tunnelcollapse" => JsDisasterType::TunnelCollapse,
            _ => JsDisasterType::Unknown,
        };

        let event_id = Uuid::new_v4();
        state.event_id = Some(event_id);
        state.disaster_type = dtype;
        state.event_start = Some(chrono::Utc::now());
        state.location = (latitude, longitude);
        state.description = description.to_string();

        // 이전 데이터 초기화
        state.zones.clear();
        state.survivors.clear();
        state.alerts.clear();

        log::info!("재난 이벤트 생성됨: {} - {}", event_id, description);

        event_id.to_string()
    }

    /// 현재 이벤트 ID를 가져옵니다.
    ///
    /// @returns {string | undefined} 이벤트 ID 또는 undefined
    #[wasm_bindgen(js_name = getEventId)]
    pub fn get_event_id(&self) -> Option<String> {
        self.state.borrow().event_id.map(|id| id.to_string())
    }

    /// 재난 유형을 가져옵니다.
    ///
    /// @returns {number} 재난 유형 열거형 값
    #[wasm_bindgen(js_name = getDisasterType)]
    pub fn get_disaster_type(&self) -> JsDisasterType {
        self.state.borrow().disaster_type
    }

    /// 현재 이벤트를 종료합니다.
    #[wasm_bindgen(js_name = closeEvent)]
    pub fn close_event(&self) {
        let mut state = self.state.borrow_mut();
        state.event_id = None;
        state.event_start = None;
        log::info!("재난 이벤트 종료됨");
    }

    // ========================================================================
    // 구역 관리
    // ========================================================================

    /// 직사각형 스캔 구역을 추가합니다.
    ///
    /// @param {string} name - 구역 이름
    /// @param {number} x - 왼쪽 상단 X 좌표 (캔버스 픽셀)
    /// @param {number} y - 왼쪽 상단 Y 좌표 (캔버스 픽셀)
    /// @param {number} width - 구역 너비 (픽셀)
    /// @param {number} height - 구역 높이 (픽셀)
    /// @returns {string} 구역 ID
    #[wasm_bindgen(js_name = addRectangleZone)]
    pub fn add_rectangle_zone(
        &self,
        name: &str,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    ) -> String {
        let mut state = self.state.borrow_mut();

        let zone = InternalZone {
            id: Uuid::new_v4(),
            name: name.to_string(),
            bounds: ZoneBounds::Rectangle {
                x,
                y,
                width,
                height,
            },
            status: JsZoneStatus::Active,
            scan_count: 0,
            detection_count: 0,
        };

        let zone_id = zone.id;
        let js_zone = zone.to_js();
        state.zones.insert(zone_id, zone);

        // 콜백 실행
        if let Some(callback) = &state.on_zone_updated {
            let this = JsValue::NULL;
            let zone_value = serde_wasm_bindgen::to_value(&js_zone).unwrap_or(JsValue::NULL);
            let _ = callback.call1(&this, &zone_value);
        }

        log::info!("직사각형 구역 추가됨: {} ({})", name, zone_id);
        zone_id.to_string()
    }

    /// 원형 스캔 구역을 추가합니다.
    ///
    /// @param {string} name - 구역 이름
    /// @param {number} centerX - 중심 X 좌표 (캔버스 픽셀)
    /// @param {number} centerY - 중심 Y 좌표 (캔버스 픽셀)
    /// @param {number} radius - 구역 반경 (픽셀)
    /// @returns {string} 구역 ID
    #[wasm_bindgen(js_name = addCircleZone)]
    pub fn add_circle_zone(&self, name: &str, center_x: f64, center_y: f64, radius: f64) -> String {
        let mut state = self.state.borrow_mut();

        let zone = InternalZone {
            id: Uuid::new_v4(),
            name: name.to_string(),
            bounds: ZoneBounds::Circle {
                center_x,
                center_y,
                radius,
            },
            status: JsZoneStatus::Active,
            scan_count: 0,
            detection_count: 0,
        };

        let zone_id = zone.id;
        let js_zone = zone.to_js();
        state.zones.insert(zone_id, zone);

        // 콜백 실행
        if let Some(callback) = &state.on_zone_updated {
            let this = JsValue::NULL;
            let zone_value = serde_wasm_bindgen::to_value(&js_zone).unwrap_or(JsValue::NULL);
            let _ = callback.call1(&this, &zone_value);
        }

        log::info!("원형 구역 추가됨: {} ({})", name, zone_id);
        zone_id.to_string()
    }

    /// 다각형 스캔 구역을 추가합니다.
    ///
    /// @param {string} name - 구역 이름
    /// @param {Float64Array} vertices - [x1, y1, x2, y2, ...] 형태의 평탄화된 좌표 배열
    /// @returns {string} 구역 ID
    #[wasm_bindgen(js_name = addPolygonZone)]
    pub fn add_polygon_zone(&self, name: &str, vertices: &[f64]) -> String {
        let mut state = self.state.borrow_mut();

        // 평탄화된 배열을 좌표 쌍으로 변환
        let vertex_pairs: Vec<(f64, f64)> = vertices
            .chunks(2)
            .filter(|chunk| chunk.len() == 2)
            .map(|chunk| (chunk[0], chunk[1]))
            .collect();

        let zone = InternalZone {
            id: Uuid::new_v4(),
            name: name.to_string(),
            bounds: ZoneBounds::Polygon {
                vertices: vertex_pairs,
            },
            status: JsZoneStatus::Active,
            scan_count: 0,
            detection_count: 0,
        };

        let zone_id = zone.id;
        let js_zone = zone.to_js();
        state.zones.insert(zone_id, zone);

        // 콜백 실행
        if let Some(callback) = &state.on_zone_updated {
            let this = JsValue::NULL;
            let zone_value = serde_wasm_bindgen::to_value(&js_zone).unwrap_or(JsValue::NULL);
            let _ = callback.call1(&this, &zone_value);
        }

        log::info!("다각형 구역 추가됨: {} ({})", name, zone_id);
        zone_id.to_string()
    }

    /// 스캔 구역을 제거합니다.
    ///
    /// @param {string} zone_id - 제거할 구역 ID
    /// @returns {boolean} 제거 성공 시 true
    #[wasm_bindgen(js_name = removeZone)]
    pub fn remove_zone(&self, zone_id: &str) -> bool {
        let mut state = self.state.borrow_mut();

        if let Ok(uuid) = Uuid::parse_str(zone_id) {
            if state.zones.remove(&uuid).is_some() {
                log::info!("구역 제거됨: {}", zone_id);
                return true;
            }
        }
        false
    }

    /// 구역 상태를 업데이트합니다.
    ///
    /// @param {string} zone_id - 구역 ID
    /// @param {number} status - 새로운 상태 (0=활성, 1=일시정지, 2=완료, 3=접근불가)
    /// @returns {boolean} 업데이트 성공 시 true
    #[wasm_bindgen(js_name = setZoneStatus)]
    pub fn set_zone_status(&self, zone_id: &str, status: u8) -> bool {
        let mut state = self.state.borrow_mut();

        if let Ok(uuid) = Uuid::parse_str(zone_id) {
            if let Some(zone) = state.zones.get_mut(&uuid) {
                zone.status = match status {
                    0 => JsZoneStatus::Active,
                    1 => JsZoneStatus::Paused,
                    2 => JsZoneStatus::Complete,
                    3 => JsZoneStatus::Inaccessible,
                    _ => return false,
                };

                let js_zone = zone.to_js();

                // 콜백 실행
                if let Some(callback) = &state.on_zone_updated {
                    let this = JsValue::NULL;
                    let zone_value = serde_wasm_bindgen::to_value(&js_zone).unwrap_or(JsValue::NULL);
                    let _ = callback.call1(&this, &zone_value);
                }

                return true;
            }
        }
        false
    }

    /// 모든 구역 정보를 가져옵니다.
    ///
    /// @returns {Array<JsScanZone>} 구역 배열
    #[wasm_bindgen(js_name = getZones)]
    pub fn get_zones(&self) -> JsValue {
        let state = self.state.borrow();
        let zones: Vec<JsScanZone> = state.zones.values().map(|z| z.to_js()).collect();
        serde_wasm_bindgen::to_value(&zones).unwrap_or(JsValue::NULL)
    }

    /// 특정 구역 정보를 가져옵니다.
    ///
    /// @param {string} zone_id - 구역 ID
    /// @returns {JsScanZone | undefined} 구역 정보 또는 undefined
    #[wasm_bindgen(js_name = getZone)]
    pub fn get_zone(&self, zone_id: &str) -> JsValue {
        let state = self.state.borrow();

        if let Ok(uuid) = Uuid::parse_str(zone_id) {
            if let Some(zone) = state.zones.get(&uuid) {
                return serde_wasm_bindgen::to_value(&zone.to_js()).unwrap_or(JsValue::NULL);
            }
        }
        JsValue::UNDEFINED
    }

    // ========================================================================
    // 생존자 관리
    // ========================================================================

    /// 생존자 감지를 시뮬레이션합니다 (테스트/데모용).
    ///
    /// @param {number} x - X 좌표 (캔버스 픽셀)
    /// @param {number} y - Y 좌표 (캔버스 픽셀)
    /// @param {number} depth - 깊이 (미터, 음수 = 매몰됨)
    /// @param {number} triage - 트리아지 상태 (0-4)
    /// @param {number} confidence - 감지 신뢰도 (0.0-1.0)
    /// @returns {string} 생존자 ID
    #[wasm_bindgen(js_name = simulateSurvivorDetection)]
    pub fn simulate_survivor_detection(
        &self,
        x: f64,
        y: f64,
        depth: f64,
        triage: u8,
        confidence: f64,
    ) -> String {
        let mut state = self.state.borrow_mut();

        // 해당 점을 포함하는 구역 탐색
        let zone_id = state
            .zones
            .iter()
            .find(|(_, z)| z.contains_point(x, y))
            .map(|(id, _)| *id)
            .unwrap_or_else(Uuid::new_v4);

        // 구역 감지 횟수 업데이트
        if let Some(zone) = state.zones.get_mut(&zone_id) {
            zone.detection_count += 1;
        }

        let triage_status = match triage {
            0 => JsTriageStatus::Immediate,
            1 => JsTriageStatus::Delayed,
            2 => JsTriageStatus::Minor,
            3 => JsTriageStatus::Deceased,
            _ => JsTriageStatus::Unknown,
        };

        let now = chrono::Utc::now();
        let survivor = InternalSurvivor {
            id: Uuid::new_v4(),
            zone_id,
            x,
            y,
            depth,
            triage_status,
            confidence: confidence.clamp(0.0, 1.0),
            breathing_rate: Some(12.0 + (confidence * 8.0)),
            heart_rate: Some(60.0 + (confidence * 40.0)),
            first_detected: now,
            last_updated: now,
            is_deteriorating: false,
            alert_sent: false,
        };

        let survivor_id = survivor.id;
        let js_survivor = survivor.to_js();
        state.survivors.insert(survivor_id, survivor);

        // 콜백 실행
        if let Some(callback) = &state.on_survivor_detected {
            let this = JsValue::NULL;
            let survivor_value =
                serde_wasm_bindgen::to_value(&js_survivor).unwrap_or(JsValue::NULL);
            let _ = callback.call1(&this, &survivor_value);
        }

        // '긴급' 또는 '응급' 생존자에 대해 경고 생성
        if triage_status == JsTriageStatus::Immediate || triage_status == JsTriageStatus::Delayed {
            self.generate_alert_internal(&mut state, survivor_id, triage_status, x, y);
        }

        log::info!(
            "생존자 감지됨: {} 위치 ({}, {}) - {:?}",
            survivor_id,
            x,
            y,
            triage_status
        );

        survivor_id.to_string()
    }

    /// 모든 생존자 목록을 가져옵니다.
    ///
    /// @returns {Array<JsSurvivor>} 생존자 배열
    #[wasm_bindgen(js_name = getSurvivors)]
    pub fn get_survivors(&self) -> JsValue {
        let state = self.state.borrow();
        let survivors: Vec<JsSurvivor> = state.survivors.values().map(|s| s.to_js()).collect();
        serde_wasm_bindgen::to_value(&survivors).unwrap_or(JsValue::NULL)
    }

    /// 트리아지 상태로 필터링된 생존자 목록을 가져옵니다.
    ///
    /// @param {number} triage - 필터링할 트리아지 상태 (0-4)
    /// @returns {Array<JsSurvivor>} 필터링된 생존자 배열
    #[wasm_bindgen(js_name = getSurvivorsByTriage)]
    pub fn get_survivors_by_triage(&self, triage: u8) -> JsValue {
        let state = self.state.borrow();
        let target_status = match triage {
            0 => JsTriageStatus::Immediate,
            1 => JsTriageStatus::Delayed,
            2 => JsTriageStatus::Minor,
            3 => JsTriageStatus::Deceased,
            _ => JsTriageStatus::Unknown,
        };

        let survivors: Vec<JsSurvivor> = state
            .survivors
            .values()
            .filter(|s| s.triage_status == target_status)
            .map(|s| s.to_js())
            .collect();

        serde_wasm_bindgen::to_value(&survivors).unwrap_or(JsValue::NULL)
    }

    /// 특정 생존자 정보를 가져옵니다.
    ///
    /// @param {string} survivor_id - 생존자 ID
    /// @returns {JsSurvivor | undefined} 생존자 정보 또는 undefined
    #[wasm_bindgen(js_name = getSurvivor)]
    pub fn get_survivor(&self, survivor_id: &str) -> JsValue {
        let state = self.state.borrow();

        if let Ok(uuid) = Uuid::parse_str(survivor_id) {
            if let Some(survivor) = state.survivors.get(&uuid) {
                return serde_wasm_bindgen::to_value(&survivor.to_js()).unwrap_or(JsValue::NULL);
            }
        }
        JsValue::UNDEFINED
    }

    /// 생존자를 구조 완료 상태로 표시합니다.
    ///
    /// @param {string} survivor_id - 생존자 ID
    /// @returns {boolean} 업데이트 성공 시 true
    #[wasm_bindgen(js_name = markSurvivorRescued)]
    pub fn mark_survivor_rescued(&self, survivor_id: &str) -> bool {
        let mut state = self.state.borrow_mut();

        if let Ok(uuid) = Uuid::parse_str(survivor_id) {
            if let Some(_survivor) = state.survivors.remove(&uuid) {
                log::info!("생존자 {} 구조 완료됨", survivor_id);
                return true;
            }
        }
        false
    }

    /// 생존자의 상태 악화 여부를 업데이트합니다.
    ///
    /// @param {string} survivor_id - 생존자 ID
    /// @param {boolean} is_deteriorating - 상태 악화 여부
    /// @returns {boolean} 업데이트 성공 시 true
    #[wasm_bindgen(js_name = setSurvivorDeteriorating)]
    pub fn set_survivor_deteriorating(&self, survivor_id: &str, is_deteriorating: bool) -> bool {
        let mut state = self.state.borrow_mut();

        if let Ok(uuid) = Uuid::parse_str(survivor_id) {
            if let Some(survivor) = state.survivors.get_mut(&uuid) {
                survivor.is_deteriorating = is_deteriorating;
                survivor.last_updated = chrono::Utc::now();

                let js_survivor = survivor.to_js();

                // 콜백 실행
                if let Some(callback) = &state.on_survivor_updated {
                    let this = JsValue::NULL;
                    let survivor_value =
                        serde_wasm_bindgen::to_value(&js_survivor).unwrap_or(JsValue::NULL);
                    let _ = callback.call1(&this, &survivor_value);
                }

                return true;
            }
        }
        false
    }

    // ========================================================================
    // 경고 관리
    // ========================================================================

    fn generate_alert_internal(
        &self,
        state: &mut DashboardState,
        survivor_id: Uuid,
        triage_status: JsTriageStatus,
        x: f64,
        y: f64,
    ) {
        let priority = match triage_status {
            JsTriageStatus::Immediate => JsAlertPriority::Critical,
            JsTriageStatus::Delayed => JsAlertPriority::High,
            JsTriageStatus::Minor => JsAlertPriority::Medium,
            _ => JsAlertPriority::Low,
        };

        let title = match triage_status {
            JsTriageStatus::Immediate => "심각: 즉각적인 구조가 필요한 생존자",
            JsTriageStatus::Delayed => "긴급: 생존자 감지 - 응급 우선순위",
            _ => "생존자 감지",
        };

        let alert = InternalAlert {
            id: Uuid::new_v4(),
            survivor_id,
            priority,
            title: title.to_string(),
            message: format!(
                "위치 ({:.0}, {:.0})에서 생존자가 감지되었습니다. 부상 분류: {:?}",
                x, y, triage_status
            ),
            recommended_action: match triage_status {
                JsTriageStatus::Immediate => "구조팀 즉시 파견 요망".to_string(),
                JsTriageStatus::Delayed => "구조팀 파견 대기 및 일정 수립".to_string(),
                _ => "지속적인 모니터링 및 상태 평가".to_string(),
            },
            triage_status,
            location_x: x,
            location_y: y,
            created_at: chrono::Utc::now(),
            acknowledged: false,
        };

        let alert_id = alert.id;
        let js_alert = alert.to_js();
        state.alerts.insert(alert_id, alert);

        // 생존자 경고 전송 표시
        if let Some(survivor) = state.survivors.get_mut(&survivor_id) {
            survivor.alert_sent = true;
        }

        // 콜백 실행
        if let Some(callback) = &state.on_alert_generated {
            let this = JsValue::NULL;
            let alert_value = serde_wasm_bindgen::to_value(&js_alert).unwrap_or(JsValue::NULL);
            let _ = callback.call1(&this, &alert_value);
        }
    }

    /// 모든 활성 경고 목록을 가져옵니다.
    ///
    /// @returns {Array<JsAlert>} 경고 배열
    #[wasm_bindgen(js_name = getAlerts)]
    pub fn get_alerts(&self) -> JsValue {
        let state = self.state.borrow();
        let alerts: Vec<JsAlert> = state
            .alerts
            .values()
            .filter(|a| !a.acknowledged)
            .map(|a| a.to_js())
            .collect();
        serde_wasm_bindgen::to_value(&alerts).unwrap_or(JsValue::NULL)
    }

    /// 경고를 확인(Acknowledge) 처리합니다.
    ///
    /// @param {string} alert_id - 경고 ID
    /// @returns {boolean} 확인 성공 시 true
    #[wasm_bindgen(js_name = acknowledgeAlert)]
    pub fn acknowledge_alert(&self, alert_id: &str) -> bool {
        let mut state = self.state.borrow_mut();

        if let Ok(uuid) = Uuid::parse_str(alert_id) {
            if let Some(alert) = state.alerts.get_mut(&uuid) {
                alert.acknowledged = true;
                log::info!("경고 {} 확인 처리됨", alert_id);
                return true;
            }
        }
        false
    }

    // ========================================================================
    // 통계 정보
    // ========================================================================

    /// 대시보드 통계 정보를 가져옵니다.
    ///
    /// @returns {JsDashboardStats} 현재 통계
    #[wasm_bindgen(js_name = getStats)]
    pub fn get_stats(&self) -> JsDashboardStats {
        let state = self.state.borrow();

        let mut immediate_count = 0u32;
        let mut delayed_count = 0u32;
        let mut minor_count = 0u32;
        let mut deceased_count = 0u32;
        let mut unknown_count = 0u32;

        for survivor in state.survivors.values() {
            match survivor.triage_status {
                JsTriageStatus::Immediate => immediate_count += 1,
                JsTriageStatus::Delayed => delayed_count += 1,
                JsTriageStatus::Minor => minor_count += 1,
                JsTriageStatus::Deceased => deceased_count += 1,
                JsTriageStatus::Unknown => unknown_count += 1,
            }
        }

        let active_zones = state
            .zones
            .values()
            .filter(|z| z.status == JsZoneStatus::Active)
            .count() as u32;

        let total_scans: u32 = state.zones.values().map(|z| z.scan_count).sum();

        let active_alerts = state.alerts.values().filter(|a| !a.acknowledged).count() as u32;

        let elapsed_seconds = state
            .event_start
            .map(|start| (chrono::Utc::now() - start).num_milliseconds() as f64 / 1000.0)
            .unwrap_or(0.0);

        JsDashboardStats {
            total_survivors: state.survivors.len() as u32,
            immediate_count,
            delayed_count,
            minor_count,
            deceased_count,
            unknown_count,
            active_zones,
            total_scans,
            active_alerts,
            elapsed_seconds,
        }
    }

    // ========================================================================
    // 콜백 등록
    // ========================================================================

    /// 생존자 감지 이벤트 콜백을 등록합니다.
    ///
    /// @param {Function} callback - 생존자 감지 시 JsSurvivor를 인자로 호출할 함수
    #[wasm_bindgen(js_name = onSurvivorDetected)]
    pub fn on_survivor_detected(&self, callback: js_sys::Function) {
        self.state.borrow_mut().on_survivor_detected = Some(callback);
    }

    /// 생존자 업데이트 이벤트 콜백을 등록합니다.
    ///
    /// @param {Function} callback - 생존자 정보 업데이트 시 JsSurvivor를 인자로 호출할 함수
    #[wasm_bindgen(js_name = onSurvivorUpdated)]
    pub fn on_survivor_updated(&self, callback: js_sys::Function) {
        self.state.borrow_mut().on_survivor_updated = Some(callback);
    }

    /// 경고 생성 이벤트 콜백을 등록합니다.
    ///
    /// @param {Function} callback - 경고 생성 시 JsAlert를 인자로 호출할 함수
    #[wasm_bindgen(js_name = onAlertGenerated)]
    pub fn on_alert_generated(&self, callback: js_sys::Function) {
        self.state.borrow_mut().on_alert_generated = Some(callback);
    }

    /// 구역 업데이트 이벤트 콜백을 등록합니다.
    ///
    /// @param {Function} callback - 구역 정보 업데이트 시 JsScanZone을 인자로 호출할 함수
    #[wasm_bindgen(js_name = onZoneUpdated)]
    pub fn on_zone_updated(&self, callback: js_sys::Function) {
        self.state.borrow_mut().on_zone_updated = Some(callback);
    }

    // ========================================================================
    // 캔버스 렌더링 헬퍼
    // ========================================================================

    /// 캔버스 컨텍스트에 모든 구역을 렌더링합니다.
    ///
    /// @param {CanvasRenderingContext2D} ctx - 캔버스 2D 컨텍스트
    #[wasm_bindgen(js_name = renderZones)]
    pub fn render_zones(&self, ctx: &web_sys::CanvasRenderingContext2d) {
        let state = self.state.borrow();

        for zone in state.zones.values() {
            let color = match zone.status {
                JsZoneStatus::Active => "rgba(0, 150, 255, 0.3)",
                JsZoneStatus::Paused => "rgba(255, 200, 0, 0.3)",
                JsZoneStatus::Complete => "rgba(0, 200, 0, 0.3)",
                JsZoneStatus::Inaccessible => "rgba(150, 150, 150, 0.3)",
            };

            let border_color = match zone.status {
                JsZoneStatus::Active => "#0096ff",
                JsZoneStatus::Paused => "#ffc800",
                JsZoneStatus::Complete => "#00c800",
                JsZoneStatus::Inaccessible => "#969696",
            };

            ctx.set_fill_style_str(color);
            ctx.set_stroke_style_str(border_color);
            ctx.set_line_width(2.0);

            match &zone.bounds {
                ZoneBounds::Rectangle {
                    x,
                    y,
                    width,
                    height,
                } => {
                    ctx.fill_rect(*x, *y, *width, *height);
                    ctx.stroke_rect(*x, *y, *width, *height);

                    // 구역 이름 표시
                    ctx.set_fill_style_str("#ffffff");
                    ctx.set_font("12px sans-serif");
                    let _ = ctx.fill_text(&zone.name, *x + 5.0, *y + 15.0);
                }
                ZoneBounds::Circle {
                    center_x,
                    center_y,
                    radius,
                } => {
                    ctx.begin_path();
                    let _ = ctx.arc(*center_x, *center_y, *radius, 0.0, std::f64::consts::TAU);
                    ctx.fill();
                    ctx.stroke();

                    // 구역 이름 표시
                    ctx.set_fill_style_str("#ffffff");
                    ctx.set_font("12px sans-serif");
                    let _ = ctx.fill_text(&zone.name, *center_x - 20.0, *center_y);
                }
                ZoneBounds::Polygon { vertices } => {
                    if !vertices.is_empty() {
                        ctx.begin_path();
                        ctx.move_to(vertices[0].0, vertices[0].1);
                        for (x, y) in vertices.iter().skip(1) {
                            ctx.line_to(*x, *y);
                        }
                        ctx.close_path();
                        ctx.fill();
                        ctx.stroke();

                        // 구역 중앙에 이름 표시
                        if !vertices.is_empty() {
                            let cx: f64 =
                                vertices.iter().map(|(x, _)| x).sum::<f64>() / vertices.len() as f64;
                            let cy: f64 =
                                vertices.iter().map(|(_, y)| y).sum::<f64>() / vertices.len() as f64;
                            ctx.set_fill_style_str("#ffffff");
                            ctx.set_font("12px sans-serif");
                            let _ = ctx.fill_text(&zone.name, cx - 20.0, cy);
                        }
                    }
                }
            }
        }
    }

    /// 캔버스 컨텍스트에 모든 생존자를 렌더링합니다.
    ///
    /// @param {CanvasRenderingContext2D} ctx - 캔버스 2D 컨텍스트
    #[wasm_bindgen(js_name = renderSurvivors)]
    pub fn render_survivors(&self, ctx: &web_sys::CanvasRenderingContext2d) {
        let state = self.state.borrow();

        for survivor in state.survivors.values() {
            let color = survivor.triage_status.color();
            let radius = if survivor.is_deteriorating { 12.0 } else { 10.0 };

            // 긴급한 생존자에 대해 바깥쪽 광광 효과 렌더링
            if survivor.triage_status == JsTriageStatus::Immediate {
                ctx.set_fill_style_str("rgba(255, 0, 0, 0.3)");
                ctx.begin_path();
                let _ = ctx.arc(survivor.x, survivor.y, radius + 8.0, 0.0, std::f64::consts::TAU);
                ctx.fill();
            }

            // 마커 렌더링
            ctx.set_fill_style_str(color);
            ctx.begin_path();
            let _ = ctx.arc(survivor.x, survivor.y, radius, 0.0, std::f64::consts::TAU);
            ctx.fill();

            // 테두리 렌더링
            ctx.set_stroke_style_str("#ffffff");
            ctx.set_line_width(2.0);
            ctx.stroke();

            // 상태 악화 표시기 렌더링
            if survivor.is_deteriorating {
                ctx.set_stroke_style_str("#ff0000");
                ctx.set_line_width(3.0);
                ctx.begin_path();
                let _ = ctx.arc(
                    survivor.x,
                    survivor.y,
                    radius + 4.0,
                    0.0,
                    std::f64::consts::TAU,
                );
                ctx.stroke();
            }

            // 매몰된 경우 깊이 표시
            if survivor.depth < 0.0 {
                ctx.set_fill_style_str("#ffffff");
                ctx.set_font("10px sans-serif");
                let depth_text = format!("{:.1}m", -survivor.depth);
                let _ = ctx.fill_text(&depth_text, survivor.x + radius + 2.0, survivor.y + 4.0);
            }
        }
    }

    // ========================================================================
    // CSI 데이터 입력 (ADR-009: 신호 파이프라인 노출)
    // ========================================================================

    /// 신호 분석을 위해 원시 CSI 진폭/위상 데이터를 대시보드에 푸시합니다.
    ///
    /// 이는 WebSocket이나 fetch 엔드포인트로부터 CSI 데이터를 수신하는 
    /// 브라우저 기반 애플리케이션의 주요 데이터 입력 경로입니다. 
    /// 데이터는 경량 신호 분석을 통해 호흡률 및 신뢰도 추정치를 추출합니다.
    ///
    /// @param {Float64Array} amplitudes - CSI 진폭 샘플들
    /// @param {Float64Array} phases - CSI 위상 샘플들 (진폭과 동일한 길이)
    /// @returns {string} 분석 결과가 포함된 JSON 문자열 또는 에러 문자열
    #[wasm_bindgen(js_name = pushCsiData)]
    pub fn push_csi_data(&self, amplitudes: &[f64], phases: &[f64]) -> String {
        if amplitudes.len() != phases.len() {
            return serde_json::json!({
                "error": "진폭과 위상의 길이는 동일해야 합니다"
            }).to_string();
        }

        if amplitudes.is_empty() {
            return serde_json::json!({
                "error": "CSI 데이터는 비어있을 수 없습니다"
            }).to_string();
        }

        // 진폭 포락선에 대해 제로 크로싱 분석을 수행하여 경량 호흡률 추출.
        // 이는 Rust의 signal 크레이트 없이 순수하게 WASM 내부에서 실행됩니다.
        let n = amplitudes.len();

        // 진폭 평균 및 분산 계산
        let mean: f64 = amplitudes.iter().sum::<f64>() / n as f64;
        let variance: f64 = amplitudes.iter()
            .map(|a| (a - mean).powi(2))
            .sum::<f64>() / n as f64;

        // 주파수 추정을 위해 제로 크로싱(평균값 교차) 횟수 산출
        let mut zero_crossings = 0usize;
        for i in 1..n {
            let prev = amplitudes[i - 1] - mean;
            let curr = amplitudes[i] - mean;
            if prev.signum() != curr.signum() {
                zero_crossings += 1;
            }
        }

        // 제로 크로싱으로부터 주파수 추정 (1사이클 = 2크로싱)
        // 전형적인 WiFi CSI 샘플링 속도를 100 Hz로 가정
        let assumed_sample_rate = 100.0_f64;
        let duration_secs = n as f64 / assumed_sample_rate;
        let estimated_freq = if duration_secs > 0.0 {
            zero_crossings as f64 / (2.0 * duration_secs)
        } else {
            0.0
        };

        // 분당 호흡수로 변환
        let breathing_rate_bpm = estimated_freq * 60.0;

        // 신호 분산 및 일관성에 기반한 신뢰도 계산
        let confidence = if variance > 0.001 && breathing_rate_bpm > 4.0 && breathing_rate_bpm < 40.0 {
            let regularity = 1.0 - (variance.sqrt() / mean.abs().max(0.01)).min(1.0);
            (regularity * 0.8 + 0.2).min(1.0)
        } else {
            0.0
        };

        // 위상 가간섭성 (위상과 진폭의 상관관계 확인)
        let phase_mean: f64 = phases.iter().sum::<f64>() / n as f64;
        let _phase_coherence: f64 = if n > 1 {
            let cov: f64 = amplitudes.iter().zip(phases.iter())
                .map(|(a, p)| (a - mean) * (p - phase_mean))
                .sum::<f64>() / n as f64;
            let std_a = variance.sqrt();
            let std_p = (phases.iter().map(|p| (p - phase_mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            if std_a > 0.0 && std_p > 0.0 { (cov / (std_a * std_p)).abs() } else { 0.0 }
        } else {
            0.0
        };

        log::debug!(
            "CSI 분석: {} 샘플, 호흡률={:.1} BPM, 신뢰도={:.2}",
            n, breathing_rate_bpm, confidence
        );

        let result = serde_json::json!({
            "accepted": true,
            "samples": n,
            "analysis": {
                "estimated_breathing_rate_bpm": breathing_rate_bpm,
                "confidence": confidence,
                "signal_variance": variance,
                "duration_secs": duration_secs,
                "zero_crossings": zero_crossings,
            }
        });

        result.to_string()
    }

    /// 현재 파이프라인 분석 설정을 가져옵니다.
    ///
    /// @returns {string} JSON 설정 정보
    #[wasm_bindgen(js_name = getPipelineConfig)]
    pub fn get_pipeline_config(&self) -> String {
        serde_json::json!({
            "sample_rate": 100.0,
            "breathing_freq_range": [0.1, 0.67],
            "heartbeat_freq_range": [0.8, 3.0],
            "min_confidence": 0.3,
            "buffer_duration_secs": 10.0,
        }).to_string()
    }

    // ========================================================================
    // WebSocket 연동
    // ========================================================================

    /// 실시간 업데이트를 위해 WebSocket에 연결합니다.
    ///
    /// @param {string} url - WebSocket URL
    /// @returns {Promise<void>} 연결 시 해결되는 Promise
    #[wasm_bindgen(js_name = connectWebSocket)]
    pub fn connect_websocket(&self, url: &str) -> js_sys::Promise {
        let state = Rc::clone(&self.state);
        let url = url.to_string();

        wasm_bindgen_futures::future_to_promise(async move {
            let ws = web_sys::WebSocket::new(&url)
                .map_err(|e| JsValue::from_str(&format!("WebSocket 생성 실패: {:?}", e)))?;

            ws.set_binary_type(web_sys::BinaryType::Arraybuffer);

            // 메시지 핸들러 설정
            let _state_clone = Rc::clone(&state);
            let onmessage_callback = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                if let Ok(txt) = e.data().dyn_into::<js_sys::JsString>() {
                    let msg: String = txt.into();
                    // 수신된 생존자 데이터 파싱 및 처리
                    if let Ok(data) = serde_json::from_str::<serde_json::Value>(&msg) {
                        if let Some(msg_type) = data.get("type").and_then(|t| t.as_str()) {
                            match msg_type {
                                "survivor_detection" => {
                                    log::info!("WebSocket을 통해 생존자 감지 정보 수신");
                                    // 생존자 데이터 처리...
                                }
                                "zone_update" => {
                                    log::info!("WebSocket을 통해 구역 업데이트 정보 수신");
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }) as Box<dyn FnMut(_)>);

            ws.set_onmessage(Some(onmessage_callback.as_ref().unchecked_ref()));
            onmessage_callback.forget();

            // 에러 핸들러 설정
            let onerror_callback = Closure::wrap(Box::new(move |e: web_sys::ErrorEvent| {
                log::error!("WebSocket 오류: {:?}", e.message());
            }) as Box<dyn FnMut(_)>);

            ws.set_onerror(Some(onerror_callback.as_ref().unchecked_ref()));
            onerror_callback.forget();

            log::info!("{}에 WebSocket 연결됨", url);

            Ok(JsValue::UNDEFINED)
        })
    }
}

impl Default for MatDashboard {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// TypeScript 타입 정의
// ============================================================================

/// TypeScript 정의 파일 생성.
/// 툴링을 위해 상수로 내보내집니다.
#[wasm_bindgen]
pub fn get_typescript_definitions() -> String {
...
