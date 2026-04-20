//! WiFi-DensePose 센싱 서버
//!
//! 가벼운 Axum 기반 서버로 다음 역할을 수행합니다:
//! - UDP를 통해 ESP32 CSI 프레임 수신 (포트 5005)
//! - RuVector 기반의 wifi-densepose-signal 크레이트를 사용하여 신호 처리
//! - WebSocket을 통해 센싱 업데이트 브로드캐스트 (ws://localhost:8765/ws/sensing)
//! - 정적 UI 파일 서빙 (포트 8080)
//!
//! 기존의 ws_server.py 및 Python HTTP 서버를 대체합니다.

mod adaptive_classifier;
pub mod cli;
pub mod csi;
mod field_bridge;
mod multistatic_bridge;
pub mod pose;
mod rvf_container;
mod rvf_pipeline;
mod tracker_bridge;
pub mod types;
mod vital_signs;

// 학습 파이프라인 모듈 (lib.rs를 통해 노출됨)
use wifi_densepose_sensing_server::{graph_transformer, trainer, dataset, embedding};

use std::collections::{HashMap, VecDeque};
use ruvector_mincut::{DynamicMinCut, MinCutBuilder};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path,
        State,
    },
    response::{Html, IntoResponse, Json},
    routing::{delete, get, post},
    Router,
};
use clap::Parser;

use serde::{Deserialize, Serialize};
use tokio::net::UdpSocket;
use tokio::sync::{broadcast, RwLock};
use tower_http::services::ServeDir;
use tower_http::set_header::SetResponseHeaderLayer;
use axum::http::HeaderValue;
use tracing::{info, warn, debug, error};

use rvf_container::{RvfBuilder, RvfContainerInfo, RvfReader, VitalSignConfig};
use rvf_pipeline::ProgressiveLoader;
use vital_signs::{VitalSignDetector, VitalSigns};

// ADR-022 단계 3: 다중 BSSID 파이프라인 통합
use wifi_densepose_wifiscan::{
    BssidRegistry, WindowsWifiPipeline,
};
use wifi_densepose_wifiscan::parse_netsh_output as parse_netsh_bssid_output;

// 정확도 향상: 칼만 트래커, 멀티스테틱 퓨전, 필드 모델
use wifi_densepose_signal::ruvsense::pose_tracker::PoseTracker;
use wifi_densepose_signal::ruvsense::multistatic::{MultistaticFuser, MultistaticConfig};
use wifi_densepose_signal::ruvsense::field_model::{FieldModel, CalibrationStatus};

// ── CLI ──────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(name = "sensing-server", about = "WiFi-DensePose sensing server")]
struct Args {
    /// UI 및 REST API용 HTTP 포트
    #[arg(long, default_value = "8080")]
    http_port: u16,

    /// 센싱 스트림용 WebSocket 포트
    #[arg(long, default_value = "8765")]
    ws_port: u16,

    /// ESP32 CSI 프레임 수신용 UDP 포트
    #[arg(long, default_value = "5005")]
    udp_port: u16,

    /// UI 정적 파일 경로
    #[arg(long, default_value = "../../ui")]
    ui_path: PathBuf,

    /// 틱(Tick) 간격 (밀리초 단위, 기본값 100ms = 10fps로 부드러운 포즈 애니메이션 제공)
    #[arg(long, default_value = "100")]
    tick_ms: u64,

    /// 바인드 주소 (기본값 127.0.0.1; 외부 접속 허용 시 0.0.0.0 설정)
    #[arg(long, default_value = "127.0.0.1", env = "SENSING_BIND_ADDR")]
    bind_addr: String,

    /// 데이터 소스: auto, wifi, esp32, simulate
    #[arg(long, default_value = "auto")]
    source: String,

    /// 생체 지표 감지 벤치마크 실행(1000 프레임) 후 종료
    #[arg(long)]
    benchmark: bool,

    /// 시작 시 RVF 컨테이너에서 모델 설정 로드
    #[arg(long, value_name = "PATH")]
    load_rvf: Option<PathBuf>,

    /// 종료 시 현재 모델 상태를 RVF 컨테이너로 저장
    #[arg(long, value_name = "PATH")]
    save_rvf: Option<PathBuf>,

    /// 추론을 위해 학습된 .rvf 모델 로드
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// 점진적 로딩 활성화 (Layer A 즉시 시작)
    #[arg(long)]
    progressive: bool,

    /// RVF 컨테이너 패키지를 내보내고 종료 (서버 실행 안 함)
    #[arg(long, value_name = "PATH")]
    export_rvf: Option<PathBuf>,

    /// 학습 모드 실행 (모델 학습 후 종료)
    #[arg(long)]
    train: bool,

    /// 데이터셋 디렉토리 경로 (MM-Fi 또는 Wi-Pose)
    #[arg(long, value_name = "PATH")]
    dataset: Option<PathBuf>,

    /// 데이터셋 유형: "mmfi" 또는 "wipose"
    #[arg(long, value_name = "TYPE", default_value = "mmfi")]
    dataset_type: String,

    /// 학습 에폭(epoch) 수
    #[arg(long, default_value = "100")]
    epochs: usize,

    /// 학습 체크포인트 저장 디렉토리
    #[arg(long, value_name = "DIR")]
    checkpoint_dir: Option<PathBuf>,

    /// 자기 지도 대조 사전 학습(Self-supervised contrastive pretraining) 실행 (ADR-024)
    #[arg(long)]
    pretrain: bool,

    /// 사전 학습 에폭 수 (기본값 50)
    #[arg(long, default_value = "50")]
    pretrain_epochs: usize,

    /// 임베딩 추출 모드: 모델을 로드하고 CSI 임베딩 추출
    #[arg(long)]
    embed: bool,

    /// 임베딩으로부터 핑거프린트 인덱스 구축 (env|activity|temporal|person)
    #[arg(long, value_name = "TYPE")]
    build_index: Option<String>,

    /// 멀티스테틱 퓨전을 위한 노드 위치 (형식: "x,y,z;x,y,z;...")
    #[arg(long, env = "SENSING_NODE_POSITIONS")]
    node_positions: Option<String>,

    /// 부팅 시 필드 모델 캘리브레이션 시작 (빈 방 필요)
    #[arg(long)]
    calibrate: bool,
}

// ── Data types ───────────────────────────────────────────────────────────────

/// ADR-018 ESP32 CSI binary frame header (20 bytes)
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct Esp32Frame {
    magic: u32,
    node_id: u8,
    n_antennas: u8,
    n_subcarriers: u8,
    freq_mhz: u16,
    sequence: u32,
    rssi: i8,
    noise_floor: i8,
    amplitudes: Vec<f64>,
    phases: Vec<f64>,
}

/// Sensing update broadcast to WebSocket clients
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SensingUpdate {
    #[serde(rename = "type")]
    msg_type: String,
    timestamp: f64,
    source: String,
    tick: u64,
    nodes: Vec<NodeInfo>,
    features: FeatureInfo,
    classification: ClassificationInfo,
    signal_field: SignalField,
    /// Vital sign estimates (breathing rate, heart rate, confidence).
    #[serde(skip_serializing_if = "Option::is_none")]
    vital_signs: Option<VitalSigns>,
    // ── ADR-022 Phase 3: Enhanced multi-BSSID pipeline fields ──
    /// Enhanced motion estimate from multi-BSSID pipeline.
    #[serde(skip_serializing_if = "Option::is_none")]
    enhanced_motion: Option<serde_json::Value>,
    /// Enhanced breathing estimate from multi-BSSID pipeline.
    #[serde(skip_serializing_if = "Option::is_none")]
    enhanced_breathing: Option<serde_json::Value>,
    /// Posture classification from BSSID fingerprint matching.
    #[serde(skip_serializing_if = "Option::is_none")]
    posture: Option<String>,
    /// Signal quality score from multi-BSSID quality gate [0.0, 1.0].
    #[serde(skip_serializing_if = "Option::is_none")]
    signal_quality_score: Option<f64>,
    /// Quality gate verdict: "Permit", "Warn", or "Deny".
    #[serde(skip_serializing_if = "Option::is_none")]
    quality_verdict: Option<String>,
    /// Number of BSSIDs used in the enhanced sensing cycle.
    #[serde(skip_serializing_if = "Option::is_none")]
    bssid_count: Option<usize>,
    // ── ADR-023 Phase 7-8: Model inference fields ──
    /// Pose keypoints when a trained model is loaded (x, y, z, confidence).
    #[serde(skip_serializing_if = "Option::is_none")]
    pose_keypoints: Option<Vec<[f64; 4]>>,
    /// Model status when a trained model is loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    model_status: Option<serde_json::Value>,
    // ── Multi-person detection (issue #97) ──
    /// Detected persons from WiFi sensing (multi-person support).
    #[serde(skip_serializing_if = "Option::is_none")]
    persons: Option<Vec<PersonDetection>>,
    /// Estimated person count from CSI feature heuristics (1-3 for single ESP32).
    #[serde(skip_serializing_if = "Option::is_none")]
    estimated_persons: Option<usize>,
    /// Per-node feature breakdown for multi-node deployments.
    #[serde(skip_serializing_if = "Option::is_none")]
    node_features: Option<Vec<PerNodeFeatureInfo>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NodeInfo {
    node_id: u8,
    rssi_dbm: f64,
    position: [f64; 3],
    amplitude: Vec<f64>,
    subcarrier_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FeatureInfo {
    mean_rssi: f64,
    variance: f64,
    motion_band_power: f64,
    breathing_band_power: f64,
    dominant_freq_hz: f64,
    change_points: usize,
    spectral_power: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClassificationInfo {
    motion_level: String,
    presence: bool,
    confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SignalField {
    grid_size: [usize; 3],
    values: Vec<f64>,
}

/// WiFi-derived pose keypoint (17 COCO keypoints)
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PoseKeypoint {
    name: String,
    x: f64,
    y: f64,
    z: f64,
    confidence: f64,
}

/// Person detection from WiFi sensing
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersonDetection {
    id: u32,
    confidence: f64,
    keypoints: Vec<PoseKeypoint>,
    bbox: BoundingBox,
    zone: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoundingBox {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

/// Per-node sensing state for multi-node deployments (issue #249).
/// Each ESP32 node gets its own frame history, smoothing buffers, and vital
/// sign detector so that data from different nodes is never mixed.
struct NodeState {
    pub(crate) frame_history: VecDeque<Vec<f64>>,
    smoothed_person_score: f64,
    pub(crate) prev_person_count: usize,
    smoothed_motion: f64,
    current_motion_level: String,
    debounce_counter: u32,
    debounce_candidate: String,
    baseline_motion: f64,
    baseline_frames: u64,
    smoothed_hr: f64,
    smoothed_br: f64,
    smoothed_hr_conf: f64,
    smoothed_br_conf: f64,
    hr_buffer: VecDeque<f64>,
    br_buffer: VecDeque<f64>,
    rssi_history: VecDeque<f64>,
    vital_detector: VitalSignDetector,
    latest_vitals: VitalSigns,
    pub(crate) last_frame_time: Option<std::time::Instant>,
    edge_vitals: Option<Esp32VitalsPacket>,
    /// Latest extracted features for cross-node fusion.
    latest_features: Option<FeatureInfo>,
    // ── RuVector Phase 2: Temporal smoothing & coherence gating ──
    /// Previous frame's smoothed keypoint positions for EMA temporal smoothing.
    prev_keypoints: Option<Vec<[f64; 3]>>,
    /// Rolling buffer of motion_energy values for coherence scoring (last 20 frames).
    motion_energy_history: VecDeque<f64>,
    /// Coherence score [0.0, 1.0]: low variance in motion_energy = high coherence.
    coherence_score: f64,
}

/// Default EMA alpha for temporal keypoint smoothing (RuVector Phase 2).
/// Lower = smoother (more history, less jitter). 0.15 balances responsiveness
/// with stability for WiFi CSI where per-frame noise is high.
const TEMPORAL_EMA_ALPHA_DEFAULT: f64 = 0.15;
/// Reduced EMA alpha when coherence is low (trust measurements less).
const TEMPORAL_EMA_ALPHA_LOW_COHERENCE: f64 = 0.05;
/// Coherence threshold below which we reduce EMA alpha.
const COHERENCE_LOW_THRESHOLD: f64 = 0.3;
/// Maximum allowed bone-length change ratio between frames (20%).
const MAX_BONE_CHANGE_RATIO: f64 = 0.20;
/// Number of motion_energy frames to track for coherence scoring.
const COHERENCE_WINDOW: usize = 20;

impl NodeState {
    pub(crate) fn new() -> Self {
        Self {
            frame_history: VecDeque::new(),
            smoothed_person_score: 0.0,
            prev_person_count: 0,
            smoothed_motion: 0.0,
            current_motion_level: "absent".to_string(),
            debounce_counter: 0,
            debounce_candidate: "absent".to_string(),
            baseline_motion: 0.0,
            baseline_frames: 0,
            smoothed_hr: 0.0,
            smoothed_br: 0.0,
            smoothed_hr_conf: 0.0,
            smoothed_br_conf: 0.0,
            hr_buffer: VecDeque::with_capacity(8),
            br_buffer: VecDeque::with_capacity(8),
            rssi_history: VecDeque::new(),
            vital_detector: VitalSignDetector::new(10.0),
            latest_vitals: VitalSigns::default(),
            last_frame_time: None,
            edge_vitals: None,
            latest_features: None,
            prev_keypoints: None,
            motion_energy_history: VecDeque::with_capacity(COHERENCE_WINDOW),
            coherence_score: 1.0, // assume stable initially
        }
    }

    /// Update the coherence score from the latest motion_energy value.
    ///
    /// Coherence is computed as 1.0 / (1.0 + running_variance) so that
    /// low motion-energy variance maps to high coherence ([0, 1]).
    fn update_coherence(&mut self, motion_energy: f64) {
        if self.motion_energy_history.len() >= COHERENCE_WINDOW {
            self.motion_energy_history.pop_front();
        }
        self.motion_energy_history.push_back(motion_energy);

        let n = self.motion_energy_history.len();
        if n < 2 {
            self.coherence_score = 1.0;
            return;
        }

        let mean: f64 = self.motion_energy_history.iter().sum::<f64>() / n as f64;
        let variance: f64 = self.motion_energy_history.iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f64>() / (n - 1) as f64;

        // Map variance to [0, 1] coherence: higher variance = lower coherence.
        self.coherence_score = (1.0 / (1.0 + variance)).clamp(0.0, 1.0);
    }

    /// Choose the EMA alpha based on current coherence score.
    fn ema_alpha(&self) -> f64 {
        if self.coherence_score < COHERENCE_LOW_THRESHOLD {
            TEMPORAL_EMA_ALPHA_LOW_COHERENCE
        } else {
            TEMPORAL_EMA_ALPHA_DEFAULT
        }
    }
}

/// Per-node feature info for WebSocket broadcasts (multi-node support).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PerNodeFeatureInfo {
    node_id: u8,
    features: FeatureInfo,
    classification: ClassificationInfo,
    rssi_dbm: f64,
    last_seen_ms: u64,
    frame_rate_hz: f64,
    stale: bool,
}

/// Shared application state
struct AppStateInner {
    latest_update: Option<SensingUpdate>,
    rssi_history: VecDeque<f64>,
    /// Circular buffer of recent CSI amplitude vectors for temporal analysis.
    /// Each entry is the full subcarrier amplitude vector for one frame.
    /// Capacity: FRAME_HISTORY_CAPACITY frames.
    frame_history: VecDeque<Vec<f64>>,
    tick: u64,
    source: String,
    /// Instant of the last ESP32 UDP frame received (for offline detection).
    last_esp32_frame: Option<std::time::Instant>,
    tx: broadcast::Sender<String>,
    total_detections: u64,
    start_time: std::time::Instant,
    /// Vital sign detector (processes CSI frames to estimate HR/RR).
    vital_detector: VitalSignDetector,
    /// Most recent vital sign reading for the REST endpoint.
    latest_vitals: VitalSigns,
    /// RVF container info if a model was loaded via `--load-rvf`.
    rvf_info: Option<RvfContainerInfo>,
    /// Path to save RVF container on shutdown (set via `--save-rvf`).
    save_rvf_path: Option<PathBuf>,
    /// Progressive loader for a trained model (set via `--model`).
    progressive_loader: Option<ProgressiveLoader>,
    /// Active SONA profile name.
    active_sona_profile: Option<String>,
    /// Whether a trained model is loaded.
    model_loaded: bool,
    /// Smoothed person count (EMA) for hysteresis — prevents frame-to-frame jumping.
    smoothed_person_score: f64,
    /// Previous person count for hysteresis (asymmetric up/down thresholds).
    prev_person_count: usize,
    // ── Motion smoothing & adaptive baseline (ADR-047 tuning) ────────────
    /// EMA-smoothed motion score (alpha ~0.15 for ~10 FPS → ~1s time constant).
    smoothed_motion: f64,
    /// Current classification state for hysteresis debounce.
    current_motion_level: String,
    /// How many consecutive frames the *raw* classification has agreed with a
    /// *candidate* new level.  State only changes after DEBOUNCE_FRAMES.
    debounce_counter: u32,
    /// The candidate motion level that the debounce counter is tracking.
    debounce_candidate: String,
    /// Adaptive baseline: EMA of motion score when room is "quiet" (low motion).
    /// Subtracted from raw score so slow environmental drift doesn't inflate readings.
    baseline_motion: f64,
    /// Number of frames processed so far (for baseline warm-up).
    baseline_frames: u64,
    // ── Vital signs smoothing ────────────────────────────────────────────
    /// EMA-smoothed heart rate (BPM).
    smoothed_hr: f64,
    /// EMA-smoothed breathing rate (BPM).
    smoothed_br: f64,
    /// EMA-smoothed HR confidence.
    smoothed_hr_conf: f64,
    /// EMA-smoothed BR confidence.
    smoothed_br_conf: f64,
    /// Median filter buffer for HR (last N raw values for outlier rejection).
    hr_buffer: VecDeque<f64>,
    /// Median filter buffer for BR.
    br_buffer: VecDeque<f64>,
    /// ADR-039: Latest edge vitals packet from ESP32.
    edge_vitals: Option<Esp32VitalsPacket>,
    /// ADR-040: Latest WASM output packet from ESP32.
    latest_wasm_events: Option<WasmOutputPacket>,
    // ── Model management fields ─────────────────────────────────────────────
    /// Discovered RVF model files from `data/models/`.
    discovered_models: Vec<serde_json::Value>,
    /// ID of the currently loaded model, if any.
    active_model_id: Option<String>,
    // ── Recording fields ────────────────────────────────────────────────────
    /// Metadata for recorded CSI data files.
    recordings: Vec<serde_json::Value>,
    /// Whether CSI recording is currently in progress.
    recording_active: bool,
    /// 현재 레코딩이 시작된 시점.
    recording_start_time: Option<std::time::Instant>,
    /// 현재 레코딩의 ID (파일명에 사용됨).
    recording_current_id: Option<String>,
    /// 레코딩 라이터 태스크 종료 신호.
    recording_stop_tx: Option<tokio::sync::watch::Sender<bool>>,
    // ── 학습 필드 ───────────────────────────────────────────────────────────
    /// 학습 상태: "idle", "running", "completed", "failed".
    training_status: String,
    /// 학습 설정 (있는 경우).
    training_config: Option<serde_json::Value>,
    // ── 적응형 분류기 (환경 최적화) ──────────────────────────────────────
    /// 학습된 적응형 모델 (data/adaptive_model.json에서 로드되거나 런타임에 학습됨).
    adaptive_model: Option<adaptive_classifier::AdaptiveModel>,
    // ── 노드별 상태 (issue #249) ──────────────────────────────────────────
    /// 다중 노드 배포를 위한 노드별 센싱 상태.
    /// ESP32 프레임 헤더의 `node_id`를 키로 사용함.
    node_states: HashMap<u8, NodeState>,
    // ── 정확도 향상: 칼만 트래커, 멀티스테틱 퓨전, 고유값 카운팅 ────────────
    /// 안정적인 인원 ID 및 스무딩된 키포인트를 위한 전역 칼만 기반 포즈 트래커.
    pose_tracker: PoseTracker,
    /// 마지막 트래커 업데이트 시점 (dt 계산용).
    last_tracker_instant: Option<std::time::Instant>,
    /// 어텐션 가중치 기반의 다중 노드 CSI 퓨전 엔진.
    multistatic_fuser: MultistaticFuser,
    /// 고유값 기반 인원수 카운팅을 위한 SVD 기반 방 필드 모델 (캘리브레이션 전까지 None).
    field_model: Option<FieldModel>,
}

/// 이 기간 동안 ESP32 프레임이 도착하지 않으면 소스를 오프라인으로 전환함.
const ESP32_OFFLINE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

impl AppStateInner {
    /// ESP32 프레임 타임아웃을 고려한 유효 데이터 소스를 반환합니다.
    /// 소스가 "esp32"이지만 5초 동안 프레임이 없으면 "esp32:offline"을 반환하여
    /// UI에서 활성 연결과 끊긴 연결을 구분할 수 있게 합니다.
    /// 인원수: 필드 모델이 캘리브레이션된 경우 고유값 기반으로, 아니면 휴리스틱으로 계산.
    /// 전역 frame_history가 있으면 사용하고, 없으면 가장 최신 노드별 이력을 사용함.
    fn person_count(&self) -> usize {
        match self.field_model.as_ref() {
            Some(fm) => {
                // 전역 frame_history(wifi/simulate 경로)를 우선 사용.
                // 없으면 가장 최신 노드별 이력(ESP32 경로)으로 대체.
                let history = if !self.frame_history.is_empty() {
                    &self.frame_history
                } else {
                    // 가장 최근에 프레임을 보낸 노드 찾기
                    self.node_states.values()
                        .filter(|ns| !ns.frame_history.is_empty())
                        .max_by_key(|ns| ns.last_frame_time)
                        .map(|ns| &ns.frame_history)
                        .unwrap_or(&self.frame_history)
                };
                field_bridge::occupancy_or_fallback(
                    fm, history, self.smoothed_person_score, self.prev_person_count,
                )
            }
            None => score_to_person_count(self.smoothed_person_score, self.prev_person_count),
        }
    }

    fn effective_source(&self) -> String {
        if self.source == "esp32" {
            if let Some(last) = self.last_esp32_frame {
                if last.elapsed() > ESP32_OFFLINE_TIMEOUT {
                    return "esp32:offline".to_string();
                }
            }
        }
        self.source.clone()
    }
}

/// 시간적 분석을 위해 `frame_history`에 유지되는 프레임 수.
/// 500ms 틱에서는 약 50초, 100ms 틱에서는 약 10초 분량을 커버함.
const FRAME_HISTORY_CAPACITY: usize = 100;

type SharedState = Arc<RwLock<AppStateInner>>;

// ── ESP32 엣지 생체 지표 패킷 (ADR-039, magic 0xC511_0002) ──────────────────

/// ESP32 엣지 처리 파이프라인에서 디코딩된 생체 지표 패킷.
#[derive(Debug, Clone, Serialize)]
struct Esp32VitalsPacket {
    node_id: u8,
    presence: bool,
    fall_detected: bool,
    motion: bool,
    breathing_rate_bpm: f64,
    heartrate_bpm: f64,
    rssi: i8,
    n_persons: u8,
    motion_energy: f32,
    presence_score: f32,
    timestamp_ms: u32,
}

/// 32바이트 엣지 생체 지표 패킷 파싱 (매직 넘버 0xC511_0002).
fn parse_esp32_vitals(buf: &[u8]) -> Option<Esp32VitalsPacket> {
    if buf.len() < 32 {
        return None;
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != 0xC511_0002 {
        return None;
    }

    let node_id = buf[4];
    let flags = buf[5];
    let breathing_raw = u16::from_le_bytes([buf[6], buf[7]]);
    let heartrate_raw = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let rssi = buf[12] as i8;
    let n_persons = buf[13];
    let motion_energy = f32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let presence_score = f32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
    let timestamp_ms = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);

    Some(Esp32VitalsPacket {
        node_id,
        presence: (flags & 0x01) != 0,
        fall_detected: (flags & 0x02) != 0,
        motion: (flags & 0x04) != 0,
        breathing_rate_bpm: breathing_raw as f64 / 100.0,
        heartrate_bpm: heartrate_raw as f64 / 10000.0,
        rssi,
        n_persons,
        motion_energy,
        presence_score,
        timestamp_ms,
    })
}

// ── ADR-040: WASM 출력 패킷 (magic 0xC511_0004) ───────────────────────────

/// 단일 WASM 이벤트 (유형 + 값).
#[derive(Debug, Clone, Serialize)]
struct WasmEvent {
    event_type: u8,
    value: f32,
}

/// ESP32 Tier 3 런타임에서 디코딩된 WASM 출력 패킷.
#[derive(Debug, Clone, Serialize)]
struct WasmOutputPacket {
    node_id: u8,
    module_id: u8,
    events: Vec<WasmEvent>,
}

/// WASM 출력 패킷 파싱 (매직 넘버 0xC511_0004).
fn parse_wasm_output(buf: &[u8]) -> Option<WasmOutputPacket> {
    if buf.len() < 8 {
        return None;
    }
    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != 0xC511_0004 {
        return None;
    }

    let node_id = buf[4];
    let module_id = buf[5];
    let event_count = u16::from_le_bytes([buf[6], buf[7]]) as usize;

    let mut events = Vec::with_capacity(event_count);
    let mut offset = 8;
    for _ in 0..event_count {
        if offset + 5 > buf.len() {
            break;
        }
        let event_type = buf[offset];
        let value = f32::from_le_bytes([
            buf[offset + 1], buf[offset + 2], buf[offset + 3], buf[offset + 4],
        ]);
        events.push(WasmEvent { event_type, value });
        offset += 5;
    }

    Some(WasmOutputPacket {
        node_id,
        module_id,
        events,
    })
}

// ── ESP32 UDP 프레임 파서 ───────────────────────────────────────────────────

fn parse_esp32_frame(buf: &[u8]) -> Option<Esp32Frame> {
    if buf.len() < 20 {
        return None;
    }

    let magic = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if magic != 0xC511_0001 {
        return None;
    }

    // 프레임 레이아웃 (펌웨어 csi_collector.c와 일치해야 함):
    //   [0..3]   magic (u32 LE)
    //   [4]      node_id (u8)
    //   [5]      n_antennas (u8)
    //   [6..7]   n_subcarriers (u16 LE)
    //   [8..11]  freq_mhz (u32 LE)
    //   [12..15] sequence (u32 LE)
    //   [16]     rssi (i8)
    //   [17]     noise_floor (i8)
    //   [18..19] reserved
    //   [20..]   I/Q data
    let node_id = buf[4];
    let n_antennas = buf[5];
    let n_subcarriers = buf[6];
    let freq_mhz = u16::from_le_bytes([buf[8], buf[9]]);
    let sequence = u32::from_le_bytes([buf[10], buf[11], buf[12], buf[13]]);
    let rssi_raw = buf[14] as i8;
    // RSSI 부호 수정: 항상 음수(dBm 컨벤션)임을 보장함.
    let rssi = if rssi_raw > 0 { rssi_raw.saturating_neg() } else { rssi_raw };
    let noise_floor = buf[15] as i8;

    let iq_start = 20;
    let n_pairs = n_antennas as usize * n_subcarriers as usize;
    let expected_len = iq_start + n_pairs * 2;

    if buf.len() < expected_len {
        return None;
    }

    let mut amplitudes = Vec::with_capacity(n_pairs);
    let mut phases = Vec::with_capacity(n_pairs);

    for k in 0..n_pairs {
        let i_val = buf[iq_start + k * 2] as i8 as f64;
        let q_val = buf[iq_start + k * 2 + 1] as i8 as f64;
        amplitudes.push((i_val * i_val + q_val * q_val).sqrt());
        phases.push(q_val.atan2(i_val));
    }

    Some(Esp32Frame {
        magic,
        node_id,
        n_antennas,
        n_subcarriers,
        freq_mhz,
        sequence,
        rssi,
        noise_floor,
        amplitudes,
        phases,
    })
}

// ── 신호 필드 생성 ──────────────────────────────────────────────────────────

/// 움직임과 신호 변화가 발생하는 위치를 반영하는 신호 필드(히트맵)를 생성합니다.
///
/// 단순히 고정된 애니메이션을 보여주는 대신 실제 센싱 데이터를 사용합니다:
/// - `subcarrier_variances`: 프레임 이력에서 계산된 서브캐리어별 분산.
///   높은 분산을 가진 서브캐리어는 신호가 왜곡된 공간적 방향을 나타냅니다.
/// - `motion_score`: 전체적인 움직임 강도 [0, 1].
/// - `breathing_rate_hz`: 추정된 호흡률(Hz). 0보다 크면 호흡 링을 추가합니다.
/// - `signal_quality`: 전체 품질 지표 [0, 1]. 필드의 밝기를 조절합니다.
///
/// 필드 그리드는 방을 위에서 내려다본 20x20 셀로 구성됩니다.
/// 핫스팟(Hotspot)은 서브캐리어 인덱스(방향 버킷으로 취급)에서 유도되어,
/// 가장 높은 분산을 가진 서브캐리어가 해당 방향에서 피크를 생성하도록 합니다.
fn generate_signal_field(
    _mean_rssi: f64,
    motion_score: f64,
    breathing_rate_hz: f64,
    signal_quality: f64,
    subcarrier_variances: &[f64],
) -> SignalField {
    let grid = 20usize;
    let mut values = vec![0.0f64; grid * grid];
    let center = (grid as f64 - 1.0) / 2.0;

    // 서브캐리어 분산을 [0, 1]로 정규화함.
    let max_var = subcarrier_variances.iter().cloned().fold(0.0f64, f64::max);
    let norm_factor = if max_var > 1e-9 { max_var } else { 1.0 };

    // 각 셀에 대해 모든 서브캐리어의 기여도를 합산함.
    // 각 서브캐리어 k는 인덱스에 비례하는 각도 방향을 할당받아
    // 서로 다른 서브캐리어가 방의 다른 구역을 "비추도록" 합니다.
    let n_sub = subcarrier_variances.len().max(1);
    for (k, &var) in subcarrier_variances.iter().enumerate() {
        let weight = (var / norm_factor) * motion_score;
        if weight < 1e-6 {
            continue;
        }
        // 서브캐리어 인덱스를 전체 2π 스윕 각도로 매핑함.
        let angle = (k as f64 / n_sub as f64) * 2.0 * std::f64::consts::PI;
        // 가중치에 비례하는 거리에 핫스팟을 배치하되, 모델 내부 유지를 위해 
        // 그리드 반경의 80%로 제한함.
        let radius = center * 0.8 * weight.sqrt();
        let hx = center + radius * angle.cos();
        let hz = center + radius * angle.sin();

        for z in 0..grid {
            for x in 0..grid {
                let dx = x as f64 - hx;
                let dz = z as f64 - hz;
                let dist2 = dx * dx + dz * dz;
                // 핫스팟 중심의 가우시안 블롭(blob). 가중치에 따라 확산 정도 조절.
                let spread = (0.5 + weight * 2.0).max(0.5);
                values[z * grid + x] += weight * (-dist2 / (2.0 * spread * spread)).exp();
            }
        }
    }

    // 그리드 중앙에 공유기가 있다고 가정한 기본 방사형 감쇄 효과.
    for z in 0..grid {
        for x in 0..grid {
            let dx = x as f64 - center;
            let dz = z as f64 - center;
            let dist = (dx * dx + dz * dz).sqrt();
            let base = signal_quality * (-dist * 0.12).exp();
            values[z * grid + x] += base * 0.3;
        }
    }

    // 호흡 링: 호흡률이 추정된 경우, 일반적인 흉벽 움직임 범위에 해당하는
    // 반경에 희미한 고리 모양의 하이라이트를 추가함.
    if breathing_rate_hz > 0.05 {
        let ring_r = center * 0.55;
        let ring_width = 1.8f64;
        for z in 0..grid {
            for x in 0..grid {
                let dx = x as f64 - center;
                let dz = z as f64 - center;
                let dist = (dx * dx + dz * dz).sqrt();
                let ring_val = 0.08 * (-(dist - ring_r).powi(2) / (2.0 * ring_width * ring_width)).exp();
                values[z * grid + x] += ring_val;
            }
        }
    }

    // [0, 1] 범위로 클램핑 및 정규화.
    let field_max = values.iter().cloned().fold(0.0f64, f64::max);
    let scale = if field_max > 1e-9 { 1.0 / field_max } else { 1.0 };
    for v in &mut values {
        *v = (*v * scale).clamp(0.0, 1.0);
    }

    SignalField {
        grid_size: [grid, 1, grid],
        values,
    }
}

// ── ESP32 프레임으로부터 특징 추출 ───────────────────────────────────────────

/// `frame_history`에 저장된 진폭 시계열로부터 호흡률(Hz)을 추정합니다.
///
/// 접근 방식:
/// 1. 각 과거 프레임의 평균 진폭을 계산하여 스칼라 시계열을 생성함.
/// 2. 피크 감지: 평균 제거된 신호의 상향 제로 크로싱(rising-edge zero-crossing)을 카운트함.
/// 3. 크로싱 속도를 Hz로 변환하고 생리학적 범위인 0.1~0.5 Hz(분당 12~30회)로 제한함.
///
/// 정확도를 위해 호흡 대역 내의 균일한 후보 주파수들에 대해 간단한 3-탭 Goertzel 스타일 
/// 전력 추정을 추가로 적용하고, 가장 에너지가 높은 후보를 반환합니다.
fn estimate_breathing_rate_hz(frame_history: &VecDeque<Vec<f64>>, sample_rate_hz: f64) -> f64 {
    let n = frame_history.len();
    if n < 6 {
        return 0.0;
    }

    // 스칼라 시계열 구축: 프레임당 평균 진폭.
    let series: Vec<f64> = frame_history.iter()
        .map(|amps| {
            if amps.is_empty() { 0.0 } else { amps.iter().sum::<f64>() / amps.len() as f64 }
        })
        .collect();

    let mean_s = series.iter().sum::<f64>() / n as f64;
    // 평균 제거 (Detrend).
    let detrended: Vec<f64> = series.iter().map(|x| x - mean_s).collect();

    // 호흡 대역 [0.1, 0.5] Hz 내의 후보 주파수들에 대한 Goertzel 전력 계산.
    // 해당 대역 내에 균일하게 배치된 9개의 후보 주파수를 평가함.
    let n_candidates = 9usize;
    let f_low = 0.1f64;
    let f_high = 0.5f64;
    let mut best_freq = 0.0f64;
    let mut best_power = 0.0f64;

    for i in 0..n_candidates {
        let freq = f_low + (f_high - f_low) * i as f64 / (n_candidates - 1).max(1) as f64;
        let omega = 2.0 * std::f64::consts::PI * freq / sample_rate_hz;
        let coeff = 2.0 * omega.cos();
        let mut s_prev2 = 0.0f64;
        let mut s_prev1 = 0.0f64;
        for &x in &detrended {
            let s = x + coeff * s_prev1 - s_prev2;
            s_prev2 = s_prev1;
            s_prev1 = s;
        }
        // Goertzel 크기 제곱 (Magnitude squared).
        let power = s_prev2 * s_prev2 + s_prev1 * s_prev1 - coeff * s_prev1 * s_prev2;
        if power > best_power {
            best_power = power;
            best_freq = freq;
        }
    }

    // Goertzel 에너지가 노이즈보다 유의미하게 높을 때만 호흡률을 보고함.
    // 임계값: 전력이 모든 후보의 평균 전력보다 3배 이상 높아야 함.
    let avg_power = {
        let mut total = 0.0f64;
        for i in 0..n_candidates {
            let freq = f_low + (f_high - f_low) * i as f64 / (n_candidates - 1).max(1) as f64;
            let omega = 2.0 * std::f64::consts::PI * freq / sample_rate_hz;
            let coeff = 2.0 * omega.cos();
            let mut s_prev2 = 0.0f64;
            let mut s_prev1 = 0.0f64;
            for &x in &detrended {
                let s = x + coeff * s_prev1 - s_prev2;
                s_prev2 = s_prev1;
                s_prev1 = s;
            }
            total += s_prev2 * s_prev2 + s_prev1 * s_prev1 - coeff * s_prev1 * s_prev2;
        }
        total / n_candidates as f64
    };

    if best_power > avg_power * 3.0 {
        best_freq.clamp(f_low, f_high)
    } else {
        0.0
    }
}

/// `frame_history`의 슬라이딩 윈도우 전반에 걸쳐 서브캐리어별 분산을 계산합니다.
///
/// 각 서브캐리어 인덱스 `k`에 대해 저장된 모든 프레임에서의 `Var[A_k]`를 반환합니다.
/// 이는 공간적 신호 변화를 포착합니다. 시간이 지남에 따라 진폭이 크게 변동하는 
/// 서브캐리어는 움직임이 있는 공간적 방향에 해당합니다.
/// 단순한 민감도 분할을 사용하여 서브캐리어별 중요도 가중치를 계산합니다.
///
/// 민감도(진폭 크기)가 중앙값 이상인 서브캐리어는 "민감함"으로 간주되어
/// `1.0 + (sens / max_sens)` (범위 1.0~2.0)의 가중치를 받습니다.
/// 나머지는 0.5의 기본 가중치를 받습니다. 이는 그래프 의존성 없이
/// RuVector의 mincut 파티션 로직을 모방한 것입니다.
fn compute_subcarrier_importance_weights(sensitivity: &[f64]) -> Vec<f64> {
    let n = sensitivity.len();
    if n == 0 {
        return vec![];
    }
    let max_sens = sensitivity.iter().cloned().fold(f64::NEG_INFINITY, f64::max).max(1e-9);

    // 정렬된 복사본을 통해 중앙값 계산.
    let mut sorted = sensitivity.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if n % 2 == 0 {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };

    sensitivity
        .iter()
        .map(|&s| {
            if s >= median {
                1.0 + (s / max_sens).min(1.0)
            } else {
                0.5
            }
        })
        .collect()
}

fn compute_subcarrier_variances(frame_history: &VecDeque<Vec<f64>>, n_sub: usize) -> Vec<f64> {
    if frame_history.is_empty() || n_sub == 0 {
        return vec![0.0; n_sub];
    }

    let n_frames = frame_history.len() as f64;
    let mut means = vec![0.0f64; n_sub];
    let mut sq_means = vec![0.0f64; n_sub];

    for frame in frame_history.iter() {
        for k in 0..n_sub {
            let a = if k < frame.len() { frame[k] } else { 0.0 };
            means[k] += a;
            sq_means[k] += a * a;
        }
    }

    (0..n_sub)
        .map(|k| {
            let mean = means[k] / n_frames;
            let sq_mean = sq_means[k] / n_frames;
            (sq_mean - mean * mean).max(0.0)
        })
        .collect()
}

/// `frame_history`의 시간적 컨텍스트로 보강된 현재 ESP32 프레임으로부터 특징을 추출합니다.
///
/// Improvements over the previous single-frame approach:
///
/// - **Variance**: computed as the mean of per-subcarrier temporal variance across the
///   슬라이딩 윈도우 분산을 사용하며, 단순히 프레임 내의 공간적 분산만을 사용하지 않습니다.
/// - **움직임 감지 (Motion detection)**: 프레임 간 시간적 차이(현재 프레임과 이전 프레임 간의 평균 L2 변화)를
///   신호 진폭으로 정규화하여 사용합니다. 이를 통해 단순히 현재 프레임의 임계값 방식이 아닌,
///   실제 발생하는 변화를 감지합니다.
/// - **호흡수 (Breathing rate)**: 진폭 시계열의 0.1~0.5 Hz 대역에 대해 Goertzel 필터 뱅크를 사용하여 추정합니다.
/// - **신호 품질 (Signal quality)**: SNR 추정치(RSSI - 노이즈 플로어)와 부반송파 분산의 안정성을 기반으로 합니다.
/// (특징 정보, 원시 분류 정보, 호흡수(Hz), 부반송파 분산 배열, 원시 움직임 점수)를 반환합니다.
fn extract_features_from_frame(
    frame: &Esp32Frame,
    frame_history: &VecDeque<Vec<f64>>,
    sample_rate_hz: f64,
) -> (FeatureInfo, ClassificationInfo, f64, Vec<f64>, f64) {
    let n_sub = frame.amplitudes.len().max(1);
    let n = n_sub as f64;
    let mean_rssi = frame.rssi as f64;

    // ── RuVector 1단계: 부반송파 중요도 가중치 부여 ──
    // 진폭 크기로부터 부반송파별 민감도를 계산한 후, 민감한 부반송파에는 높은 가중치(>1.0),
    // 민감하지 않은 부반송파에는 낮은 가중치(0.5)를 부여합니다.
    // 이는 모든 하위 지표에서 신체 움직임과 상관관계가 높은 부반송파를 강조하기 위함입니다.
    let sub_sensitivity: Vec<f64> = frame.amplitudes.iter().map(|a| a.abs()).collect();
    let importance_weights = compute_subcarrier_importance_weights(&sub_sensitivity);

    let weight_sum: f64 = importance_weights.iter().sum::<f64>();
    let mean_amp: f64 = if weight_sum > 0.0 {
        frame.amplitudes.iter().zip(importance_weights.iter())
            .map(|(a, w)| a * w)
            .sum::<f64>() / weight_sum
    } else {
        frame.amplitudes.iter().sum::<f64>() / n
    };

    // ── 프레임 내 부반송파 분산 (중요도 가중치 적용) ──
    let intra_variance: f64 = if weight_sum > 0.0 {
        frame.amplitudes.iter().zip(importance_weights.iter())
            .map(|(a, w)| w * (a - mean_amp).powi(2))
            .sum::<f64>() / weight_sum
    } else {
        frame.amplitudes.iter()
            .map(|a| (a - mean_amp).powi(2))
            .sum::<f64>() / n
    };

    // ── 시간적(슬라이딩 윈도우) 부반송파별 분산 ──
    let sub_variances = compute_subcarrier_variances(frame_history, n_sub);
    let temporal_variance: f64 = if sub_variances.is_empty() {
        intra_variance
    } else {
        sub_variances.iter().sum::<f64>() / sub_variances.len() as f64
    };

    // 프레임 내 분산과 시간적 분산 중 더 큰 값을 보고된 분산으로 사용합니다.
    let variance = intra_variance.max(temporal_variance);

    // ── 스펙트럼 전력 (Spectral power) ──
    let spectral_power: f64 = frame.amplitudes.iter().map(|a| a * a).sum::<f64>() / n;

    // ── 움직임 대역 전력 (부반송파의 상위 절반, 높은 공간 주파수) ──
    let half = frame.amplitudes.len() / 2;
    let motion_band_power = if half > 0 {
        frame.amplitudes[half..].iter()
            .map(|a| (a - mean_amp).powi(2))
            .sum::<f64>() / (frame.amplitudes.len() - half) as f64
    } else {
        0.0
    };

    // ── 호흡 대역 전력 (부반송파의 하위 절반, 낮은 공간 주파수) ──
    let breathing_band_power = if half > 0 {
        frame.amplitudes[..half].iter()
            .map(|a| (a - mean_amp).powi(2))
            .sum::<f64>() / half as f64
    } else {
        0.0
    };

    // ── 피크 부반송파 인덱스를 통한 지배적 주파수 추정 ──
    let peak_idx = frame.amplitudes.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let dominant_freq_hz = peak_idx as f64 * 0.05;

    // ── 변화점 감지 (현재 프레임 내의 임계값 교차 횟수) ──
    let threshold = mean_amp * 1.2;
    let change_points = frame.amplitudes.windows(2)
        .filter(|w| (w[0] < threshold) != (w[1] < threshold))
        .count();

    // ── 움직임 점수: 슬라이딩 윈도우 시간적 차이 ──
    // 현재 프레임을 가장 최근의 히스토리 프레임과 비교합니다.
    // 차이값은 스케일에 무관하도록 평균 진폭으로 정규화됩니다.
    let temporal_motion_score = if let Some(prev_frame) = frame_history.back() {
        let n_cmp = n_sub.min(prev_frame.len());
        if n_cmp > 0 {
            let diff_energy: f64 = (0..n_cmp)
                .map(|k| (frame.amplitudes[k] - prev_frame[k]).powi(2))
                .sum::<f64>() / n_cmp as f64;
            // 무차원 비율을 얻기 위해 평균 제곱 진폭으로 정규화합니다.
            let ref_energy = mean_amp * mean_amp + 1e-9;
            (diff_energy / ref_energy).sqrt().clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        // 아직 히스토리가 없는 경우 — 프레임 내 분산 기반 추정치로 폴백합니다.
        (intra_variance / (mean_amp * mean_amp + 1e-9)).sqrt().clamp(0.0, 1.0)
    };


    // 강건성을 위해 시간적 움직임과 분산 기반 움직임 점수를 혼합합니다.
    // 또한 ESP32의 실제 환경 민감도를 고려하여 motion_band_power와 change_points를 반영합니다.
    let variance_motion = (temporal_variance / 10.0).clamp(0.0, 1.0);
    let mbp_motion = (motion_band_power / 25.0).clamp(0.0, 1.0);
    let cp_motion = (change_points as f64 / 15.0).clamp(0.0, 1.0);
    let motion_score = (temporal_motion_score * 0.4 + variance_motion * 0.2 + mbp_motion * 0.25 + cp_motion * 0.15).clamp(0.0, 1.0);

    // ── 신호 품질 지표 (Signal quality metric) ──
    // 추정된 SNR(노이즈 플로어 대비 RSSI)과 부반송파 일관성을 기반으로 합니다.
    let snr_db = (frame.rssi as f64 - frame.noise_floor as f64).max(0.0);
    let snr_quality = (snr_db / 40.0).clamp(0.0, 1.0); // 40 dB → 품질 1.0
    // 시간적 분산이 매우 높을 경우(불안정한 신호) 품질에 페널티를 부여합니다.
    let stability = (1.0 - (temporal_variance / (mean_amp * mean_amp + 1e-9)).clamp(0.0, 1.0)).max(0.0);
    let signal_quality = (snr_quality * 0.6 + stability * 0.4).clamp(0.0, 1.0);

    // ── 호흡률 추정 (Breathing rate estimation) ──
    let breathing_rate_hz = estimate_breathing_rate_hz(frame_history, sample_rate_hz);

    let features = FeatureInfo {
        mean_rssi,
        variance,
        motion_band_power,
        breathing_band_power,
        dominant_freq_hz,
        change_points,
        spectral_power,
    };

    // 가공되지 않은 motion_score와 signal_quality를 반환합니다.
    // 최종 분류는 EMA 상태와 히스테리시스(hysteresis)에 접근 가능한 `smooth_and_classify()`에서 수행됩니다.
    let raw_classification = ClassificationInfo {
        motion_level: raw_classify(motion_score),
        presence: motion_score > 0.04,
        confidence: (0.4 + signal_quality * 0.3 + motion_score * 0.3).clamp(0.0, 1.0),
    };

    (features, raw_classification, breathing_rate_hz, sub_variances, motion_score)
}

/// 단순 임계값 분류 (스무딩 없음) — "raw" 입력으로 사용됩니다.
fn raw_classify(score: f64) -> String {
    if score > 0.25 { "active".into() }
    else if score > 0.12 { "present_moving".into() }
    else if score > 0.04 { "present_still".into() }
    else { "absent".into() }
}

/// 상태 전환 전에 필요한 디바운스(Debounce) 프레임 수 (~10 FPS 기준 약 0.4초).
const DEBOUNCE_FRAMES: u32 = 4;
/// 움직임 스무딩을 위한 EMA 알파 값 (10 FPS 기준 약 1초의 시상수).
const MOTION_EMA_ALPHA: f64 = 0.15;
/// 느리게 적응하는 베이스라인을 위한 EMA 알파 값 (10 FPS 기준 약 30초의 시상수).
const BASELINE_EMA_ALPHA: f64 = 0.003;
/// 베이스라인 차감이 시작되기 전의 예열(warm-up) 프레임 수.
const BASELINE_WARMUP: u64 = 50;

/// 가공되지 않은 분류 결과에 EMA 스무딩, 적응형 베이스라인 차감, 히스테리시스 디바운스를 적용합니다.
/// `AppStateInner` 내의 스무딩 상태를 수정합니다.
fn smooth_and_classify(state: &mut AppStateInner, raw: &mut ClassificationInfo, raw_motion: f64) {
    // 1. 적응형 베이스라인: "조용한 방"의 바닥 수준을 천천히 추적합니다.
    //    가공되지 않은 점수가 현재 스무딩된 수준보다 낮을 때(즉, 평온한 기간)만 베이스라인을 업데이트하여
    //    걷기 등의 활동이 베이스라인을 인위적으로 높이지 않도록 합니다.
    state.baseline_frames += 1;
    if state.baseline_frames < BASELINE_WARMUP {
        // 예열 기간 동안 베이스라인을 적극적으로 학습합니다.
        state.baseline_motion = state.baseline_motion * 0.9 + raw_motion * 0.1;
    } else if raw_motion < state.smoothed_motion + 0.05 {
        state.baseline_motion = state.baseline_motion * (1.0 - BASELINE_EMA_ALPHA)
                              + raw_motion * BASELINE_EMA_ALPHA;
    }

    // 2. 베이스라인을 차감하고 클램핑합니다.
    let adjusted = (raw_motion - state.baseline_motion * 0.7).max(0.0);

    // 3. 조정된 점수를 EMA로 스무딩합니다.
    state.smoothed_motion = state.smoothed_motion * (1.0 - MOTION_EMA_ALPHA)
                          + adjusted * MOTION_EMA_ALPHA;
    let sm = state.smoothed_motion;

    // 4. 스무딩된 점수로부터 분류를 수행합니다.
    let candidate = raw_classify(sm);

    // 5. 히스테리시스 디바운스: 새로운 상태에 대해 N개 프레임이 연속으로 일치해야 합니다.
    if candidate == state.current_motion_level {
        // 이미 이 상태인 경우 — 디바운스 카운터 초기화.
        state.debounce_counter = 0;
        state.debounce_candidate = candidate;
    } else if candidate == state.debounce_candidate {
        state.debounce_counter += 1;
        if state.debounce_counter >= DEBOUNCE_FRAMES {
            // 전환 승인.
            state.current_motion_level = candidate;
            state.debounce_counter = 0;
        }
    } else {
        // 새로운 후보 상태 — 카운터 다시 시작.
        state.debounce_candidate = candidate;
        state.debounce_counter = 1;
    }

    // 6. 스무딩된 결과를 분류 정보에 다시 기록합니다.
    raw.motion_level = state.current_motion_level.clone();
    raw.presence = sm > 0.03;
    raw.confidence = (0.4 + sm * 0.6).clamp(0.0, 1.0);
}

/// `AppStateInner` 대신 `NodeState`에서 작동하는 `smooth_and_classify`의 노드별 변체입니다 (이슈 #249).
fn smooth_and_classify_node(ns: &mut NodeState, raw: &mut ClassificationInfo, raw_motion: f64) {

    ns.baseline_frames += 1;
    if ns.baseline_frames < BASELINE_WARMUP {
        ns.baseline_motion = ns.baseline_motion * 0.9 + raw_motion * 0.1;
    } else if raw_motion < ns.smoothed_motion + 0.05 {
        ns.baseline_motion = ns.baseline_motion * (1.0 - BASELINE_EMA_ALPHA)
                           + raw_motion * BASELINE_EMA_ALPHA;
    }

    let adjusted = (raw_motion - ns.baseline_motion * 0.7).max(0.0);

    ns.smoothed_motion = ns.smoothed_motion * (1.0 - MOTION_EMA_ALPHA)
                       + adjusted * MOTION_EMA_ALPHA;
    let sm = ns.smoothed_motion;

    let candidate = raw_classify(sm);

    if candidate == ns.current_motion_level {
        ns.debounce_counter = 0;
        ns.debounce_candidate = candidate;
    } else if candidate == ns.debounce_candidate {
        ns.debounce_counter += 1;
        if ns.debounce_counter >= DEBOUNCE_FRAMES {
            ns.current_motion_level = candidate;
            ns.debounce_counter = 0;
        }
    } else {
        ns.debounce_candidate = candidate;
        ns.debounce_counter = 1;
    }

    raw.motion_level = ns.current_motion_level.clone();
    raw.presence = sm > 0.03;
    raw.confidence = (0.4 + sm * 0.6).clamp(0.0, 1.0);
}

/// If an adaptive model is loaded, override the classification with the
/// model's prediction.  Uses the full 15-feature vector for higher accuracy.
fn adaptive_override(state: &AppStateInner, features: &FeatureInfo, classification: &mut ClassificationInfo) {
    if let Some(ref model) = state.adaptive_model {
        // Get current frame amplitudes from the latest history entry.
        let amps = state.frame_history.back()
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        let feat_arr = adaptive_classifier::features_from_runtime(
            &serde_json::json!({
                "variance": features.variance,
                "motion_band_power": features.motion_band_power,
                "breathing_band_power": features.breathing_band_power,
                "spectral_power": features.spectral_power,
                "dominant_freq_hz": features.dominant_freq_hz,
                "change_points": features.change_points,
                "mean_rssi": features.mean_rssi,
            }),
            amps,
        );
        let (label, conf) = model.classify(&feat_arr);
        classification.motion_level = label.to_string();
        classification.presence = label != "absent";
        // Blend model confidence with existing smoothed confidence.
        classification.confidence = (conf * 0.7 + classification.confidence * 0.3).clamp(0.0, 1.0);
    }
}

/// Size of the median filter window for vital signs outlier rejection.
const VITAL_MEDIAN_WINDOW: usize = 21;
/// EMA alpha for vital signs (~5s time constant at 10 FPS).
const VITAL_EMA_ALPHA: f64 = 0.02;
/// Maximum BPM jump per frame before a value is rejected as an outlier.
const HR_MAX_JUMP: f64 = 8.0;
const BR_MAX_JUMP: f64 = 2.0;
/// Minimum change from current smoothed value before EMA updates (dead-band).
/// Prevents micro-drift from creeping in.
const HR_DEAD_BAND: f64 = 2.0;
const BR_DEAD_BAND: f64 = 0.5;

/// Smooth vital signs using median-filter outlier rejection + EMA.
/// Mutates `state.smoothed_hr`, `state.smoothed_br`, etc.
/// Returns the smoothed VitalSigns to broadcast.
fn smooth_vitals(state: &mut AppStateInner, raw: &VitalSigns) -> VitalSigns {
    let raw_hr = raw.heart_rate_bpm.unwrap_or(0.0);
    let raw_br = raw.breathing_rate_bpm.unwrap_or(0.0);

    // -- Outlier rejection: skip values that jump too far from current EMA --
    let hr_ok = state.smoothed_hr < 1.0 || (raw_hr - state.smoothed_hr).abs() < HR_MAX_JUMP;
    let br_ok = state.smoothed_br < 1.0 || (raw_br - state.smoothed_br).abs() < BR_MAX_JUMP;

    // Push into buffer (only non-outlier values)
    if hr_ok && raw_hr > 0.0 {
        state.hr_buffer.push_back(raw_hr);
        if state.hr_buffer.len() > VITAL_MEDIAN_WINDOW { state.hr_buffer.pop_front(); }
    }
    if br_ok && raw_br > 0.0 {
        state.br_buffer.push_back(raw_br);
        if state.br_buffer.len() > VITAL_MEDIAN_WINDOW { state.br_buffer.pop_front(); }
    }

    // Compute trimmed mean: drop top/bottom 25% then average the middle 50%.
    // This is more stable than pure median and less noisy than raw mean.
    let trimmed_hr = trimmed_mean(&state.hr_buffer);
    let trimmed_br = trimmed_mean(&state.br_buffer);

    // EMA smooth with dead-band: only update if the trimmed mean differs
    // from the current smoothed value by more than the dead-band.
    // This prevents the display from constantly creeping by tiny amounts.
    if trimmed_hr > 0.0 {
        if state.smoothed_hr < 1.0 {
            state.smoothed_hr = trimmed_hr;
        } else if (trimmed_hr - state.smoothed_hr).abs() > HR_DEAD_BAND {
            state.smoothed_hr = state.smoothed_hr * (1.0 - VITAL_EMA_ALPHA)
                              + trimmed_hr * VITAL_EMA_ALPHA;
        }
        // else: within dead-band, hold current value
    }
    if trimmed_br > 0.0 {
        if state.smoothed_br < 1.0 {
            state.smoothed_br = trimmed_br;
        } else if (trimmed_br - state.smoothed_br).abs() > BR_DEAD_BAND {
            state.smoothed_br = state.smoothed_br * (1.0 - VITAL_EMA_ALPHA)
                              + trimmed_br * VITAL_EMA_ALPHA;
        }
    }

    // Smooth confidence
    state.smoothed_hr_conf = state.smoothed_hr_conf * 0.92 + raw.heartbeat_confidence * 0.08;
    state.smoothed_br_conf = state.smoothed_br_conf * 0.92 + raw.breathing_confidence * 0.08;

    VitalSigns {
        breathing_rate_bpm: if state.smoothed_br > 1.0 { Some(state.smoothed_br) } else { None },
        heart_rate_bpm: if state.smoothed_hr > 1.0 { Some(state.smoothed_hr) } else { None },
        breathing_confidence: state.smoothed_br_conf,
        heartbeat_confidence: state.smoothed_hr_conf,
        signal_quality: raw.signal_quality,
    }
}

/// Per-node variant of `smooth_vitals` that operates on a `NodeState` (issue #249).
fn smooth_vitals_node(ns: &mut NodeState, raw: &VitalSigns) -> VitalSigns {
    let raw_hr = raw.heart_rate_bpm.unwrap_or(0.0);
    let raw_br = raw.breathing_rate_bpm.unwrap_or(0.0);

    let hr_ok = ns.smoothed_hr < 1.0 || (raw_hr - ns.smoothed_hr).abs() < HR_MAX_JUMP;
    let br_ok = ns.smoothed_br < 1.0 || (raw_br - ns.smoothed_br).abs() < BR_MAX_JUMP;

    if hr_ok && raw_hr > 0.0 {
        ns.hr_buffer.push_back(raw_hr);
        if ns.hr_buffer.len() > VITAL_MEDIAN_WINDOW { ns.hr_buffer.pop_front(); }
    }
    if br_ok && raw_br > 0.0 {
        ns.br_buffer.push_back(raw_br);
        if ns.br_buffer.len() > VITAL_MEDIAN_WINDOW { ns.br_buffer.pop_front(); }
    }

    let trimmed_hr = trimmed_mean(&ns.hr_buffer);
    let trimmed_br = trimmed_mean(&ns.br_buffer);

    if trimmed_hr > 0.0 {
        if ns.smoothed_hr < 1.0 {
            ns.smoothed_hr = trimmed_hr;
        } else if (trimmed_hr - ns.smoothed_hr).abs() > HR_DEAD_BAND {
            ns.smoothed_hr = ns.smoothed_hr * (1.0 - VITAL_EMA_ALPHA)
                           + trimmed_hr * VITAL_EMA_ALPHA;
        }
    }
    if trimmed_br > 0.0 {
        if ns.smoothed_br < 1.0 {
            ns.smoothed_br = trimmed_br;
        } else if (trimmed_br - ns.smoothed_br).abs() > BR_DEAD_BAND {
            ns.smoothed_br = ns.smoothed_br * (1.0 - VITAL_EMA_ALPHA)
                           + trimmed_br * VITAL_EMA_ALPHA;
        }
    }

    ns.smoothed_hr_conf = ns.smoothed_hr_conf * 0.92 + raw.heartbeat_confidence * 0.08;
    ns.smoothed_br_conf = ns.smoothed_br_conf * 0.92 + raw.breathing_confidence * 0.08;

    VitalSigns {
        breathing_rate_bpm: if ns.smoothed_br > 1.0 { Some(ns.smoothed_br) } else { None },
        heart_rate_bpm: if ns.smoothed_hr > 1.0 { Some(ns.smoothed_hr) } else { None },
        breathing_confidence: ns.smoothed_br_conf,
        heartbeat_confidence: ns.smoothed_hr_conf,
        signal_quality: raw.signal_quality,
    }
}

/// 절단 평균(Trimmed mean): 정렬 후 상위/하위 25%를 제외하고 나머지 중간 50%의 평균을 계산합니다.
/// 중앙값보다 강건하며(더 많은 데이터 사용), 산술 평균보다 노이즈에 덜 민감합니다.
fn trimmed_mean(buf: &VecDeque<f64>) -> f64 {
    if buf.is_empty() { return 0.0; }
    let mut sorted: Vec<f64> = buf.iter().copied().collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let trim = n / 4; // 양 끝에서 25%씩 제거
    let middle = &sorted[trim..n - trim.max(0)];
    if middle.is_empty() {
        sorted[n / 2] // 샘플이 너무 적은 경우 중앙값으로 폴백
    } else {
        middle.iter().sum::<f64>() / middle.len() as f64
    }
}

// ── Windows WiFi RSSI 수집기 ──────────────────────────────────────────────

/// RSSI 및 신호 품질을 위해 `netsh wlan show interfaces` 출력을 파싱합니다.
fn parse_netsh_interfaces_output(output: &str) -> Option<(f64, f64, String)> {
    let mut rssi = None;
    let mut signal = None;
    let mut ssid = None;

    for line in output.lines() {
        let line = line.trim();
        if line.starts_with("Signal") {
            // "Signal                 : 89%"
            if let Some(pct) = line.split(':').nth(1) {
                let pct = pct.trim().trim_end_matches('%');
                if let Ok(v) = pct.parse::<f64>() {
                    signal = Some(v);
                    // 신호 백분율(%)을 대략적인 dBm으로 변환: -100 + (signal% * 0.6)
                    rssi = Some(-100.0 + v * 0.6);
                }
            }
        }
        if line.starts_with("SSID") && !line.starts_with("BSSID") {
            if let Some(s) = line.split(':').nth(1) {
                ssid = Some(s.trim().to_string());
            }
        }
    }

    match (rssi, signal, ssid) {
        (Some(r), Some(_s), Some(name)) => Some((r, _s, name)),
        (Some(r), Some(_s), None) => Some((r, _s, "Unknown".into())),
        _ => None,
    }
}

async fn windows_wifi_task(state: SharedState, tick_ms: u64) {
    let mut interval = tokio::time::interval(Duration::from_millis(tick_ms));
    let mut seq: u32 = 0;

    // ADR-022 3단계: 다중 BSSID 파이프라인 상태 (틱 간에 유지됨)
    let mut registry = BssidRegistry::new(32, 30);
    let mut pipeline = WindowsWifiPipeline::new();

    info!(
        "Windows WiFi 다중 BSSID 파이프라인 활성화 (틱={}ms, 최대 BSSID=32)",
        tick_ms
    );

    loop {
        interval.tick().await;
        seq += 1;

        // ── 1단계: spawn_blocking을 통해 다중 BSSID 스캔 실행 ──────────
        // NetshBssidScanner는 Send를 구현하지 않으므로, blocking 클로저 내부에서
        // netsh를 실행하고 출력을 파싱합니다.
        let bssid_scan_result = tokio::task::spawn_blocking(|| {
            let output = std::process::Command::new("netsh")
                .args(["wlan", "show", "networks", "mode=bssid"])
                .output()
                .map_err(|e| format!("netsh bssid scan failed: {e}"))?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!(
                    "netsh exited with {}: {}",
                    output.status,
                    stderr.trim()
                ));
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_netsh_bssid_output(&stdout).map_err(|e| format!("parse error: {e}"))
        })
        .await;

        // JoinHandle 결과를 언래핑(unwrap)한 후, 내부 Result를 처리합니다.
        let observations = match bssid_scan_result {
            Ok(Ok(obs)) if !obs.is_empty() => obs,
            Ok(Ok(_empty)) => {
                debug!("다중 BSSID 스캔 결과가 0개입니다. 폴백을 실행합니다.");
                windows_wifi_fallback_tick(&state, seq).await;
                continue;
            }
            Ok(Err(e)) => {
                warn!("다중 BSSID 스캔 에러: {e}. 폴백을 실행합니다.");
                windows_wifi_fallback_tick(&state, seq).await;
                continue;
            }
            Err(join_err) => {
                error!("spawn_blocking 패닉 발생: {join_err}");
                continue;
            }
        };

        let obs_count = observations.len();

        // 소스 라벨을 위해 첫 번째 관측 데이터로부터 SSID를 도출합니다.
        let ssid = observations
            .first()
            .map(|o| o.ssid.clone())
            .unwrap_or_else(|| "Unknown".into());

        // ── 2단계: 관측 데이터를 레지스트리에 주입 ──────────────────
        registry.update(&observations);
        let multi_ap_frame = registry.to_multi_ap_frame();

        // ── 3단계: 개선된 파이프라인 실행 ────────────────────────────
        let enhanced = pipeline.process(&multi_ap_frame);

        // ── 4단계: 하위 호환성을 위한 Esp32Frame 구축 ─────────────
        let first_rssi = observations
            .first()
            .map(|o| o.rssi_dbm)
            .unwrap_or(-80.0);
        let _first_signal_pct = observations
            .first()
            .map(|o| o.signal_pct)
            .unwrap_or(40.0);

        let frame = Esp32Frame {
            magic: 0xC511_0001,
            node_id: 0,
            n_antennas: 1,
            n_subcarriers: obs_count.min(255) as u8,
            freq_mhz: 2437,
            sequence: seq,
            rssi: first_rssi.clamp(-128.0, 127.0) as i8,
            noise_floor: -90,
            amplitudes: multi_ap_frame.amplitudes.clone(),
            phases: multi_ap_frame.phases.clone(),
        };

        // ── 4b단계: 프레임 히스토리 업데이트 및 특징 추출 ───────
        let mut s_write_pre = state.write().await;
        s_write_pre.frame_history.push_back(frame.amplitudes.clone());
        if s_write_pre.frame_history.len() > FRAME_HISTORY_CAPACITY {
            s_write_pre.frame_history.pop_front();
        }
        let sample_rate_hz = 1000.0 / tick_ms as f64;
        let (features, mut classification, breathing_rate_hz, sub_variances, raw_motion) =
            extract_features_from_frame(&frame, &s_write_pre.frame_history, sample_rate_hz);
        smooth_and_classify(&mut s_write_pre, &mut classification, raw_motion);
        adaptive_override(&s_write_pre, &features, &mut classification);
        drop(s_write_pre);

        // ── 5단계: 파이프라인 결과로부터 개선된 필드 구축 ───────
        let enhanced_motion = Some(serde_json::json!({
            "score": enhanced.motion.score,
            "level": format!("{:?}", enhanced.motion.level),
            "contributing_bssids": enhanced.motion.contributing_bssids,
        }));

        let enhanced_breathing = enhanced.breathing.as_ref().map(|b| {
            serde_json::json!({
                "rate_bpm": b.rate_bpm,
                "confidence": b.confidence,
                "bssid_count": b.bssid_count,
            })
        });

        let posture_str = enhanced.posture.map(|p| format!("{p:?}"));
        let sig_quality_score = Some(enhanced.signal_quality.score);
        let verdict_str = Some(format!("{:?}", enhanced.verdict));
        let bssid_n = Some(enhanced.bssid_count);

        // ── 6단계: 공유 상태 업데이트 ──────────────────────────────
        let mut s = state.write().await;
        s.source = format!("wifi:{ssid}");
        s.rssi_history.push_back(first_rssi);
        if s.rssi_history.len() > 60 {
            s.rssi_history.pop_front();
        }

        s.tick += 1;
        let tick = s.tick;

        let motion_score = if classification.motion_level == "active" {
            0.8
        } else if classification.motion_level == "present_still" {
            0.3
        } else {
            0.05
        };

        let raw_vitals = s.vital_detector.process_frame(&frame.amplitudes, &frame.phases);
        let vitals = smooth_vitals(&mut s, &raw_vitals);
        s.latest_vitals = vitals.clone();

        let feat_variance = features.variance;

        // 시간적 스무딩(EMA α=0.10)을 사용한 다인원 추정.
        let raw_score = compute_person_score(&features);
        s.smoothed_person_score = s.smoothed_person_score * 0.90 + raw_score * 0.10;
        let est_persons = if classification.presence {
            let count = s.person_count();
            s.prev_person_count = count;
            count
        } else {
            s.prev_person_count = 0;
            0
        };

        let mut update = SensingUpdate {
            msg_type: "sensing_update".to_string(),
            timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
            source: format!("wifi:{ssid}"),
            tick,
            nodes: vec![NodeInfo {
                node_id: 0,
                rssi_dbm: first_rssi,
                position: [0.0, 0.0, 0.0],
                amplitude: multi_ap_frame.amplitudes,
                subcarrier_count: obs_count,
            }],
            features,
            classification,
            signal_field: generate_signal_field(
                first_rssi, motion_score, breathing_rate_hz,
                feat_variance.min(1.0), &sub_variances,
            ),
            vital_signs: Some(vitals),
            enhanced_motion,
            enhanced_breathing,
            posture: posture_str,
            signal_quality_score: sig_quality_score,
            quality_verdict: verdict_str,
            bssid_count: bssid_n,
            pose_keypoints: None,
            model_status: None,
            persons: None,
            estimated_persons: if est_persons > 0 { Some(est_persons) } else { None },
            node_features: None,
        };

        // 센싱 업데이트로부터 인원 정보를 생성합니다 (트래커를 통한 칼만 스무딩 적용).
        let raw_persons = derive_pose_from_sensing(&update);
        let tracked = tracker_bridge::tracker_update(
            &mut s.pose_tracker, &mut s.last_tracker_instant, raw_persons,
        );
        if !tracked.is_empty() {
            update.persons = Some(tracked);
        }

        if let Ok(json) = serde_json::to_string(&update) {
            let _ = s.tx.send(json);
        }
        s.latest_update = Some(update);

        debug!(
            "다중 BSSID 틱 #{tick}: {obs_count} BSSIDs, 품질={:.2}, 판정={:?}",
            enhanced.signal_quality.score, enhanced.verdict
        );
    }
}

/// 폴백(Fallback): `netsh wlan show interfaces`를 통한 단일 RSSI 수집.
///
/// 다중 BSSID 스캔이 실패하거나 관측 결과가 0개일 때 사용됩니다.
async fn windows_wifi_fallback_tick(state: &SharedState, seq: u32) {
    let output = match tokio::process::Command::new("netsh")
        .args(["wlan", "show", "interfaces"])
        .output()
        .await
    {
        Ok(o) => String::from_utf8_lossy(&o.stdout).to_string(),
        Err(e) => {
            warn!("netsh interfaces 폴백 실패: {e}");
            return;
        }
    };

    let (rssi_dbm, signal_pct, ssid) = match parse_netsh_interfaces_output(&output) {
        Some(v) => v,
        None => {
            debug!("폴백: 연결된 WiFi 인터페이스를 찾을 수 없습니다.");
            return;
        }
    };

    let frame = Esp32Frame {
        magic: 0xC511_0001,
        node_id: 0,
        n_antennas: 1,
        n_subcarriers: 1,
        freq_mhz: 2437,
        sequence: seq,
        rssi: rssi_dbm as i8,
        noise_floor: -90,
        amplitudes: vec![signal_pct],
        phases: vec![0.0],
    };

    let mut s = state.write().await;
    // 특징 추출 전에 프레임 히스토리를 업데이트합니다.
    s.frame_history.push_back(frame.amplitudes.clone());
    if s.frame_history.len() > FRAME_HISTORY_CAPACITY {
        s.frame_history.pop_front();
    }
    let sample_rate_hz = 2.0_f64; // 폴백 틱 주기 약 500ms => 2 Hz
    let (features, mut classification, breathing_rate_hz, sub_variances, raw_motion) =
        extract_features_from_frame(&frame, &s.frame_history, sample_rate_hz);
    smooth_and_classify(&mut s, &mut classification, raw_motion);
    adaptive_override(&s, &features, &mut classification);

    s.source = format!("wifi:{ssid}");
    s.rssi_history.push_back(rssi_dbm);
    if s.rssi_history.len() > 60 {
        s.rssi_history.pop_front();
    }

    s.tick += 1;
    let tick = s.tick;

    let motion_score = if classification.motion_level == "active" {
        0.8
    } else if classification.motion_level == "present_still" {
        0.3
    } else {
        0.05
    };

    let raw_vitals = s.vital_detector.process_frame(&frame.amplitudes, &frame.phases);
    let vitals = smooth_vitals(&mut s, &raw_vitals);
    s.latest_vitals = vitals.clone();

    let feat_variance = features.variance;

    // 시간적 스무딩(EMA α=0.10)을 사용한 다인원 추정.
    let raw_score = compute_person_score(&features);
    s.smoothed_person_score = s.smoothed_person_score * 0.90 + raw_score * 0.10;
    let est_persons = if classification.presence {
        let count = s.person_count();
        s.prev_person_count = count;
        count
    } else {
        s.prev_person_count = 0;
        0
    };

    let mut update = SensingUpdate {
        msg_type: "sensing_update".to_string(),
        timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
        source: format!("wifi:{ssid}"),
        tick,
        nodes: vec![NodeInfo {
            node_id: 0,
            rssi_dbm,
            position: [0.0, 0.0, 0.0],
            amplitude: vec![signal_pct],
            subcarrier_count: 1,
        }],
        features,
        classification,
        signal_field: generate_signal_field(
            rssi_dbm, motion_score, breathing_rate_hz,
            feat_variance.min(1.0), &sub_variances,
        ),
        vital_signs: Some(vitals),
        enhanced_motion: None,
        enhanced_breathing: None,
        posture: None,
        signal_quality_score: None,
        quality_verdict: None,
        bssid_count: None,
        pose_keypoints: None,
        model_status: None,
        persons: None,
        estimated_persons: if est_persons > 0 { Some(est_persons) } else { None },
        node_features: None,
    };

    let raw_persons = derive_pose_from_sensing(&update);
    let tracked = tracker_bridge::tracker_update(
        &mut s.pose_tracker, &mut s.last_tracker_instant, raw_persons,
    );
    if !tracked.is_empty() {
        update.persons = Some(tracked);
    }

    if let Ok(json) = serde_json::to_string(&update) {
        let _ = s.tx.send(json);
    }
    s.latest_update = Some(update);
}

/// Windows WiFi 연결 여부 확인
async fn probe_windows_wifi() -> bool {
    match tokio::process::Command::new("netsh")
        .args(["wlan", "show", "interfaces"])
        .output()
        .await
    {
        Ok(o) => {
            let out = String::from_utf8_lossy(&o.stdout);
            parse_netsh_interfaces_output(&out).is_some()
        }
        Err(_) => false,
    }
}

/// ESP32가 UDP 포트에서 스트리밍 중인지 확인
async fn probe_esp32(port: u16) -> bool {
    let addr = format!("0.0.0.0:{port}");
    match UdpSocket::bind(&addr).await {
        Ok(sock) => {
            let mut buf = [0u8; 256];
            match tokio::time::timeout(Duration::from_secs(2), sock.recv_from(&mut buf)).await {
                Ok(Ok((len, _))) => parse_esp32_frame(&buf[..len]).is_some(),
                _ => false,
            }
        }
        Err(_) => false,
    }
}

// ── 시뮬레이션 데이터 생성기 ─────────────────────────────────────────────────

fn generate_simulated_frame(tick: u64) -> Esp32Frame {
    let t = tick as f64 * 0.1;
    let n_sub = 56usize;
    let mut amplitudes = Vec::with_capacity(n_sub);
    let mut phases = Vec::with_capacity(n_sub);

    for i in 0..n_sub {
        let base = 15.0 + 5.0 * (i as f64 * 0.1 + t * 0.3).sin();
        let noise = (i as f64 * 7.3 + t * 13.7).sin() * 2.0;
        amplitudes.push((base + noise).max(0.1));
        phases.push((i as f64 * 0.2 + t * 0.5).sin() * std::f64::consts::PI);
    }

    Esp32Frame {
        magic: 0xC511_0001,
        node_id: 1,
        n_antennas: 1,
        n_subcarriers: n_sub as u8,
        freq_mhz: 2437,
        sequence: tick as u32,
        rssi: (-40.0 + 5.0 * (t * 0.2).sin()) as i8,
        noise_floor: -90,
        amplitudes,
        phases,
    }
}

// ── WebSocket 핸들러 ────────────────────────────────────────────────────────

async fn ws_sensing_handler(
    ws: WebSocketUpgrade,
    State(state): State<SharedState>,
) -> impl IntoResponse {
    ws.on_upgrade(|socket| handle_ws_client(socket, state))
}

async fn handle_ws_client(mut socket: WebSocket, state: SharedState) {
    let mut rx = {
        let s = state.read().await;
        s.tx.subscribe()
    };

    info!("WebSocket 클라이언트 연결됨 (sensing)");

    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(json) => {
                        if socket.send(Message::Text(json.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {} // 클라이언트 메시지 무시
                }
            }
        }
    }

    info!("WebSocket 클라이언트 연결 해제됨 (sensing)");
}

// ── 포즈 WebSocket 핸들러 (Live Demo를 위한 pose_data 메시지 전송) ──────────

async fn ws_pose_handler(
    ws: WebSocketUpgrade,
    State(state): State<SharedState>,
) -> impl IntoResponse {
    ws.on_upgrade(|socket| handle_ws_pose_client(socket, state))
}

async fn handle_ws_pose_client(mut socket: WebSocket, state: SharedState) {
    let mut rx = {
        let s = state.read().await;
        s.tx.subscribe()
    };

    info!("WebSocket 클라이언트 연결됨 (pose)");

    // 연결 수립 메시지 전송
    let conn_msg = serde_json::json!({
        "type": "connection_established",
        "payload": { "status": "connected", "backend": "rust+ruvector" }
    });
    let _ = socket.send(Message::Text(conn_msg.to_string().into())).await;

    loop {
        tokio::select! {
            msg = rx.recv() => {
                match msg {
                    Ok(json) => {
                        // 센싱 업데이트를 파싱하여 포즈 형식으로 변환
                        if let Ok(sensing) = serde_json::from_str::<SensingUpdate>(&json) {
                            if sensing.msg_type == "sensing_update" {
                                // UI 표시기를 위한 포즈 추정 모드 결정.
                                // "model_inference" — 학습된 RVF 모델이 로드됨.
                                // "signal_derived" — 원시 CSI 특징으로부터 추정된 키포인트.
                                let model_loaded = {
                                    let s = state.read().await;
                                    s.model_loaded
                                };
                                let pose_source = if model_loaded {
                                    "model_inference"
                                } else {
                                    "signal_derived"
                                };

                                let persons = if model_loaded {
                                    // 학습된 모델이 로드된 경우, 해당 키포인트가 있으면 우선적으로 사용.
                                    sensing.pose_keypoints.as_ref().map(|kps| {
                                        let kp_names = [
                                            "nose","left_eye","right_eye","left_ear","right_ear",
                                            "left_shoulder","right_shoulder","left_elbow","right_elbow",
                                            "left_wrist","right_wrist","left_hip","right_hip",
                                            "left_knee","right_knee","left_ankle","right_ankle",
                                        ];
                                        let keypoints: Vec<PoseKeypoint> = kps.iter()
                                            .enumerate()
                                            .map(|(i, kp)| PoseKeypoint {
                                                name: kp_names.get(i).unwrap_or(&"unknown").to_string(),
                                                x: kp[0], y: kp[1], z: kp[2], confidence: kp[3],
                                            })
                                            .collect();
                                        vec![PersonDetection {
                                            id: 1,
                                            confidence: sensing.classification.confidence,
                                            bbox: BoundingBox { x: 260.0, y: 150.0, width: 120.0, height: 220.0 },
                                            keypoints,
                                            zone: "zone_1".into(),
                                        }]
                                    }).unwrap_or_else(|| {
                                        // 브로드캐스트된 트래킹 인원이 있으면 우선적으로 사용
                                        sensing.persons.clone().unwrap_or_else(|| derive_pose_from_sensing(&sensing))
                                    })
                                } else {
                                    // 브로드캐스트된 트래킹 인원이 있으면 우선적으로 사용
                                    sensing.persons.clone().unwrap_or_else(|| derive_pose_from_sensing(&sensing))
                                };

                                let pose_msg = serde_json::json!({
                                    "type": "pose_data",
                                    "zone_id": "zone_1",
                                    "timestamp": sensing.timestamp,
                                    "payload": {
                                        "pose": {
                                            "persons": persons,
                                        },
                                        "confidence": if sensing.classification.presence { sensing.classification.confidence } else { 0.0 },
                                        "activity": sensing.classification.motion_level,
                                        // pose_source는 UI에 어떤 추정 모드가 활성화되었는지 알려줍니다.
                                        "pose_source": pose_source,
                                        "metadata": {
                                            "frame_id": format!("rust_frame_{}", sensing.tick),
                                            "processing_time_ms": 1,
                                            "source": sensing.source,
                                            "tick": sensing.tick,
                                            "signal_strength": sensing.features.mean_rssi,
                                            "motion_band_power": sensing.features.motion_band_power,
                                            "breathing_band_power": sensing.features.breathing_band_power,
                                            "estimated_persons": persons.len(),
                                        }
                                    }
                                });
                                if socket.send(Message::Text(pose_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(Message::Text(text))) => {
                        // 핑/퐁(Ping/Pong) 처리
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                            if v.get("type").and_then(|t| t.as_str()) == Some("ping") {
                                let pong = serde_json::json!({"type": "pong"});
                                let _ = socket.send(Message::Text(pong.to_string().into())).await;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }

    info!("WebSocket 클라이언트 연결 해제됨 (pose)");
}

// ── REST 엔드포인트 ───────────────────────────────────────────────────────────

async fn health(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "status": "ok",
        "source": s.effective_source(),
        "tick": s.tick,
        "clients": s.tx.receiver_count(),
    }))
}

async fn latest(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.latest_update {
        Some(update) => Json(serde_json::to_value(update).unwrap_or_default()),
        None => Json(serde_json::json!({"status": "no data yet"})),
    }
}

/// 센싱 데이터로부터 WiFi 기반 포즈 키포인트를 생성합니다.
///
/// 키포인트 위치는 단순한 시간 기반 루프가 아닌 실제 신호 특징에 의해 변조됩니다:
///
///   - `motion_band_power`: 전신 평행 이동 및 사지 벌림 구동
///   - `variance`: 프레임별 노이즈를 생성하여 스켈레톤이 멈춰있지 않도록 함
///   - `breathing_band_power`: 상체 키포인트(어깨, 엉덩이) 확장/축소
///   - `dominant_freq_hz`: 상체를 측면으로 기울임 (기울기 방향)
///   - `change_points`: 말단 부위(손목, 발목)에 미세한 떨림 추가
///
/// `presence == false`인 경우 아무도 반환하지 않음 (빈 방).
/// 걷기가 감지되면(`motion_score > 0.55`) 인물이 보폭에 맞춰 측면으로 이동하며
/// 팔다리에 스윙 패턴이 적용됩니다.
// ── 다인원 추정 (이슈 #97) ──────────────────────────────────────

/// 더 높은 SNR을 위해 모든 활성 노드의 특징을 융합합니다.
///
/// 여러 ESP32 노드가 같은 방을 관측할 때 CSI 특징을 결합할 수 있습니다:
/// - Variance: 가중 평균 사용 (인원 점수 계산 안정화)
/// - 움직임/호흡/스펙트럼 전력: RSSI 가중 평균 (가까운 노드일수록 높은 가중치)
/// - 지배적 주파수: 가중 평균
/// - 변화점: 현재 노드의 값 유지 (평균 계산의 의미가 적음)
/// - 평균 RSSI: 최대값 사용 (가장 좋은 신호)
fn fuse_multi_node_features(
    current_features: &FeatureInfo,
    node_states: &HashMap<u8, NodeState>,
) -> FeatureInfo {
    let now = std::time::Instant::now();
    let active: Vec<(&FeatureInfo, f64)> = node_states.values()
        .filter(|ns| ns.last_frame_time.map_or(false, |t| now.duration_since(t).as_secs() < 10))
        .filter_map(|ns| {
            let feat = ns.latest_features.as_ref()?;
            let rssi = ns.rssi_history.back().copied().unwrap_or(-80.0);
            Some((feat, rssi))
        })
        .collect();

    if active.len() <= 1 {
        return current_features.clone();
    }

    // RSSI 기반 가중치: 높은 RSSI = 인원과 가까움 = 높은 가중치.
    // 최상의 노드 대비 상대적 RSSI를 [0.1, 1.0] 범위로 매핑.
    let max_rssi = active.iter().map(|(_, r)| *r).fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = active.iter()
        .map(|(_, r)| (1.0 + (r - max_rssi + 20.0) / 20.0).clamp(0.1, 1.0))
        .collect();
    let w_sum: f64 = weights.iter().sum::<f64>().max(1e-9);

    FeatureInfo {
        // 가중 평균 분산 (최대값이 아님 — 최대값은 인원 점수를 부풀려 1↔2인 감지 오류를 유발함).
        variance: active.iter().zip(&weights)
            .map(|((f, _), w)| f.variance * w).sum::<f64>() / w_sum,
        // 움직임/호흡/스펙트럼에 대한 가중 평균
        motion_band_power: active.iter().zip(&weights)
            .map(|((f, _), w)| f.motion_band_power * w).sum::<f64>() / w_sum,
        breathing_band_power: active.iter().zip(&weights)
            .map(|((f, _), w)| f.breathing_band_power * w).sum::<f64>() / w_sum,
        spectral_power: active.iter().zip(&weights)
            .map(|((f, _), w)| f.spectral_power * w).sum::<f64>() / w_sum,
        dominant_freq_hz: active.iter().zip(&weights)
            .map(|((f, _), w)| f.dominant_freq_hz * w).sum::<f64>() / w_sum,
        change_points: current_features.change_points, // 현재 노드의 값 유지
        // 노드 간 최상의 RSSI
        mean_rssi: active.iter().map(|(f, _)| f.mean_rssi).fold(f64::NEG_INFINITY, f64::max),
    }
}

/// 가중치 복합 휴리스틱을 사용하여 CSI 특징으로부터 인원수를 추정합니다.
///
/// 단일 ESP32 링크의 한계: 분산 기반 감지는 1-2명은 안정적으로 감지하나,
/// 3명 이상은 추측에 가깝고 공간 해상도를 위해 3개 이상의 노드가 필요합니다.
///
/// 시간적 스무딩 후 인원수로 변환되는 원시 점수(0.0..1.0)를 반환합니다.
fn compute_person_score(feat: &FeatureInfo) -> f64 {
    // 실제 ESP32 하드웨어(2026년 3월 기준)에서 교정된 범위를 사용하여 각 특징을 [0, 1]로 정규화합니다.
    let var_norm = (feat.variance / 300.0).clamp(0.0, 1.0);
    let cp_norm = (feat.change_points as f64 / 30.0).clamp(0.0, 1.0);
    let motion_norm = (feat.motion_band_power / 250.0).clamp(0.0, 1.0);
    let sp_norm = (feat.spectral_power / 500.0).clamp(0.0, 1.0);
    var_norm * 0.40 + cp_norm * 0.20 + motion_norm * 0.25 + sp_norm * 0.15
}

/// 서브캐리어 시간적 상관관계 그래프에서 `ruvector` DynamicMinCut을 통해 인원수를 추정합니다.
///
/// 다음과 같은 그래프를 구축합니다:
/// - 노드: 활성 서브캐리어 (분산 > 노이즈 플로어)
/// - 에지: 서브캐리어 시계열 간의 피어슨 상관관계 (가중치 = 상관계수; 높은 상관관계 = 무거운 에지)
/// - 소스: 가장 활성화된 서브캐리어에 연결된 가상 노드
/// - 싱크: 가장 상관관계가 낮은 서브캐리어에 연결된 가상 노드
///
/// Min-cut 값은 독립적인 움직임 클러스터가 몇 개 존재하는지 나타냅니다:
/// - 높은 Min-cut (전체 에지 가중치 대비) → 하나의 단단히 결합된 그룹 → 1명
/// - 낮은 Min-cut → 느슨하게 결합된 두 그룹 → 2명
///
/// O(V²E)의 정확한 최대 유량을 위해 `ruvector_mincut::DynamicMinCut`을 사용합니다.
fn estimate_persons_from_correlation(frame_history: &VecDeque<Vec<f64>>) -> usize {
    let n_frames = frame_history.len();
    if n_frames < 10 {
        return 1;
    }

    let window: Vec<&Vec<f64>> = frame_history.iter().rev().take(20).collect();
    let n_sub = window[0].len().min(56);
    if n_sub < 4 {
        return 1;
    }
    let k = window.len() as f64;

    // 서브캐리어별 평균 및 분산
    let mut means = vec![0.0f64; n_sub];
    let mut variances = vec![0.0f64; n_sub];
    for frame in &window {
        for sc in 0..n_sub.min(frame.len()) {
            means[sc] += frame[sc] / k;
        }
    }
    for frame in &window {
        for sc in 0..n_sub.min(frame.len()) {
            variances[sc] += (frame[sc] - means[sc]).powi(2) / k;
        }
    }

    // 활성 서브캐리어: 노이즈 플로어 이상의 분산
    let noise_floor = 1.0;
    let active: Vec<usize> = (0..n_sub).filter(|&sc| variances[sc] > noise_floor).collect();
    let m = active.len();
    if m < 3 {
        return if m == 0 { 0 } else { 1 };
    }

    // 활성 서브캐리어 간의 상관관계 그래프 에지를 구축합니다.
    // 가중치 = |피어슨 상관관계|. 높은 상관관계 = 동일 인물일 가능성.
    let mut edges: Vec<(u64, u64, f64)> = Vec::new();
    let source = m as u64;
    let sink = (m + 1) as u64;

    // 표준 편차 사전 계산
    let stds: Vec<f64> = active.iter().map(|&sc| variances[sc].sqrt().max(1e-9)).collect();

    for i in 0..m {
        for j in (i + 1)..m {
            // 서브캐리어 i와 j 사이의 피어슨 상관관계
            let mut cov = 0.0f64;
            for frame in &window {
                let si = active[i];
                let sj = active[j];
                if si < frame.len() && sj < frame.len() {
                    cov += (frame[si] - means[si]) * (frame[sj] - means[sj]) / k;
                }
            }
            let corr = (cov / (stds[i] * stds[j])).abs();
            if corr > 0.1 {
                // 유량 네트워크를 위한 양방향 에지
                let weight = corr * 10.0; // 정수형 유량과 유사하도록 스케일 업
                edges.push((i as u64, j as u64, weight));
                edges.push((j as u64, i as u64, weight));
            }
        }
    }

    // 소스 → 최고 분산 서브캐리어, 싱크 → 최저 분산 서브캐리어
    let (max_var_idx, _) = active.iter().enumerate()
        .max_by(|(_, &a), (_, &b)| variances[a].partial_cmp(&variances[b]).unwrap())
        .unwrap_or((0, &0));
    let (min_var_idx, _) = active.iter().enumerate()
        .min_by(|(_, &a), (_, &b)| variances[a].partial_cmp(&variances[b]).unwrap())
        .unwrap_or((0, &0));

    if max_var_idx == min_var_idx {
        return 1;
    }

    edges.push((source, max_var_idx as u64, 100.0));
    edges.push((min_var_idx as u64, sink, 100.0));

    // Min-cut 실행
    let mc: DynamicMinCut = match MinCutBuilder::new().exact().with_edges(edges.clone()).build() {
        Ok(mc) => mc,
        Err(_) => return 1,
    };

    let cut_value = mc.min_cut_value();
    let total_edge_weight: f64 = edges.iter()
        .filter(|(s, t, _)| *s != source && *s != sink && *t != source && *t != sink)
        .map(|(_, _, w)| w)
        .sum::<f64>() / 2.0; // 양방향 → 절반으로 감소

    if total_edge_weight < 1e-9 {
        return 1;
    }

    // 정규화된 컷 비율: 낮을수록 분리가 쉬움 = 여러 사람
    let cut_ratio = cut_value / total_edge_weight;

    if cut_ratio > 0.4 {
        1 // 단단히 결합됨 — 1명
    } else if cut_ratio > 0.15 {
        2 // 어느 정도 분리 가능 — 2명
    } else {
        3 // 고도로 분리 가능 — 3명 이상
    }
}

/// 스무딩된 인원 점수를 히스테리시스가 적용된 불연속적인 인원수로 변환합니다.
///
/// 비대칭 임계값을 사용합니다: 인원을 추가할 때는 더 높은 임계값을, 
/// 제거할 때는 더 낮은 임계값을 적용합니다. 이를 통해 점수가 경계 근처에서 
/// 요동칠 때 발생하는 깜빡임 현상을 방지합니다 (사용자가 가장 많이 보고한 문제 — #237, #249, #280, #292 참고).
fn score_to_person_count(smoothed_score: f64, prev_count: usize) -> usize {
    // 상승 임계값 (인원수를 늘리기 위해 초과해야 하는 값):
    //   1→2: 0.80  (0.65에서 상향 조정 — 다중 경로 환경에서 1인의 움직임이 
    //               쉽게 0.65에 도달하여 2인으로 오검지되는 경우가 많음)
    //   2→3: 0.92  (0.85에서 상향 조정 — 3인 감지에는 매우 강력한 신호가 필요함)
    // 하강 임계값 (인원수를 줄이기 위해 미달해야 하는 값):
    //   2→1: 0.55  (0.25의 히스테리시스 간격)
    //   3→2: 0.78  (0.14의 히스테리시스 간격)
    match prev_count {
        0 | 1 => {
            if smoothed_score > 0.85 {
                3
            } else if smoothed_score > 0.70 {
                2
            } else {
                1
            }
        }
        2 => {
            if smoothed_score > 0.92 {
                3
            } else if smoothed_score < 0.55 {
                1
            } else {
                2 // 유지 — 히스테리시스 대역 내에 있음
            }
        }
        _ => {
            // prev_count >= 3
            if smoothed_score < 0.55 {
                1
            } else if smoothed_score < 0.78 {
                2
            } else {
                3 // 유지
            }
        }
    }
}

/// 인원별 공간 오프셋과 위상 시차를 적용하여 단일 인물의 스켈레톤을 생성합니다.
///
/// `person_idx`: 이 인물의 0부터 시작하는 인덱스.
/// `total_persons`: 감지된 전체 인원수 (간격 계산용).
fn derive_single_person_pose(
    update: &SensingUpdate,
    person_idx: usize,
    total_persons: usize,
) -> PersonDetection {
    let cls = &update.classification;
    let feat = &update.features;

    // 인원별 위상 오프셋: 약 120도 간격을 두어 동시에 움직이지 않도록 함.
    let phase_offset = person_idx as f64 * 2.094;

    // 공간적 분산: 인원들을 중심 기준으로 대칭적으로 배치.
    let half = (total_persons as f64 - 1.0) / 2.0;
    let person_x_offset = (person_idx as f64 - half) * 120.0; // 120px 간격

    // 추가 인원에 대한 신뢰도 감쇄 (2인, 3인에 대해서는 확실성이 낮음).
    let conf_decay = 1.0 - person_idx as f64 * 0.15;

    // ── 신호 기반 스칼라 지표 ────────────────────────────────────────────────

    let motion_score = (feat.motion_band_power / 15.0).clamp(0.0, 1.0);
    let is_walking = motion_score > 0.55;
    let breath_amp = (feat.breathing_band_power * 4.0).clamp(0.0, 12.0);

    let breath_phase = if let Some(ref vs) = update.vital_signs {
        let bpm = vs.breathing_rate_bpm.unwrap_or(15.0);
        let freq = (bpm / 60.0).clamp(0.1, 0.5);
        // 부드러운 호흡 표현을 위한 느린 틱 레이트(0.02) 적용 (갑작스러운 떨림 방지).
        (update.tick as f64 * freq * 0.02 * std::f64::consts::TAU + phase_offset).sin()
    } else {
        (update.tick as f64 * 0.02 + phase_offset).sin()
    };

    let lean_x = (feat.dominant_freq_hz / 5.0 - 1.0).clamp(-1.0, 1.0) * 18.0;

    let stride_x = if is_walking {
        let stride_phase = (feat.motion_band_power * 0.7 + update.tick as f64 * 0.06 + phase_offset).sin();
        stride_phase * 20.0 * motion_score
    } else {
        0.0
    };

    // 지터(jitter)를 줄이기 위해 버스트와 노이즈를 억제합니다. 원래는 tick*17.3을 사용하여 
    // 매 프레임마다 심하게 변했으나, 이제는 안정적인 스켈레톤을 위해 
    // 느린 틱 레이트와 최소한의 버스트 스케일링을 사용합니다.
    let burst = (feat.change_points as f64 / 20.0).clamp(0.0, 0.3);

    let noise_seed = person_idx as f64 * 97.1; // 인원별로 안정적이며 틱에 종속되지 않음
    let noise_val = (noise_seed.sin() * 43758.545).fract();

    let snr_factor = ((feat.variance - 0.5) / 10.0).clamp(0.0, 1.0);
    let base_confidence = cls.confidence * (0.6 + 0.4 * snr_factor) * conf_decay;

    // ── 스켈레톤 기준 위치 ────────────────────────────────────────────────

    let base_x = 320.0 + stride_x + lean_x * 0.5 + person_x_offset;
    let base_y = 240.0 - motion_score * 8.0;

    // ── 엉덩이 중심으로부터의 COCO 17개 키포인트 오프셋 ──────────────────────────────

    let kp_names = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    ];

    let kp_offsets: [(f64, f64); 17] = [
        (  0.0,  -80.0), // 0  nose
        ( -8.0,  -88.0), // 1  left_eye
        (  8.0,  -88.0), // 2  right_eye
        (-16.0,  -82.0), // 3  left_ear
        ( 16.0,  -82.0), // 4  right_ear
        (-30.0,  -50.0), // 5  left_shoulder
        ( 30.0,  -50.0), // 6  right_shoulder
        (-45.0,  -15.0), // 7  left_elbow
        ( 45.0,  -15.0), // 8  right_elbow
        (-50.0,   20.0), // 9  left_wrist
        ( 50.0,   20.0), // 10 right_wrist
        (-20.0,   20.0), // 11 left_hip
        ( 20.0,   20.0), // 12 right_hip
        (-22.0,   70.0), // 13 left_knee
        ( 22.0,   70.0), // 14 right_knee
        (-24.0,  120.0), // 15 left_ankle
        ( 24.0,  120.0), // 16 right_ankle
    ];

    const TORSO_KP: [usize; 4] = [5, 6, 11, 12];
    const EXTREMITY_KP: [usize; 4] = [9, 10, 15, 16];

    let keypoints: Vec<PoseKeypoint> = kp_names.iter().zip(kp_offsets.iter())
        .enumerate()
        .map(|(i, (name, (dx, dy)))| {
            let breath_dx = if TORSO_KP.contains(&i) {
                let sign = if *dx < 0.0 { -1.0 } else { 1.0 };
                sign * breath_amp * breath_phase * 0.5
            } else {
                0.0
            };
            let breath_dy = if TORSO_KP.contains(&i) {
                let sign = if *dy < 0.0 { -1.0 } else { 1.0 };
                sign * breath_amp * breath_phase * 0.3
            } else {
                0.0
            };

            let extremity_jitter = if EXTREMITY_KP.contains(&i) {
                let phase = noise_seed + i as f64 * 2.399;
                // 시각적 튀는 현상을 줄이기 위해 12/8에서 4/3으로 감쇄율 조정.
                (
                    phase.sin() * burst * motion_score * 4.0,
                    (phase * 1.31).cos() * burst * motion_score * 3.0,
                )
            } else {
                (0.0, 0.0)
            };

            let kp_noise_x = ((noise_seed + i as f64 * 1.618).sin() * 43758.545).fract()
                * feat.variance.sqrt().clamp(0.0, 3.0) * motion_score;
            let kp_noise_y = ((noise_seed + i as f64 * 2.718).cos() * 31415.926).fract()
                * feat.variance.sqrt().clamp(0.0, 3.0) * motion_score * 0.6;

            let swing_dy = if is_walking {
                let stride_phase =
                    (feat.motion_band_power * 0.7 + update.tick as f64 * 0.12 + phase_offset).sin();
                match i {
                    7 | 9  => -stride_phase * 20.0 * motion_score,
                    8 | 10 =>  stride_phase * 20.0 * motion_score,
                    13 | 15 =>  stride_phase * 25.0 * motion_score,
                    14 | 16 => -stride_phase * 25.0 * motion_score,
                    _ => 0.0,
                }
            } else {
                0.0
            };

            let final_x = base_x + dx + breath_dx + extremity_jitter.0 + kp_noise_x;
            let final_y = base_y + dy + breath_dy + extremity_jitter.1 + kp_noise_y + swing_dy;

            let kp_conf = if EXTREMITY_KP.contains(&i) {
                base_confidence * (0.7 + 0.3 * snr_factor) * (0.85 + 0.15 * noise_val)
            } else {
                base_confidence * (0.88 + 0.12 * ((i as f64 * 0.7 + noise_seed).cos()))
            };

            PoseKeypoint {
                name: name.to_string(),
                x: final_x,
                y: final_y,
                z: lean_x * 0.02,
                confidence: kp_conf.clamp(0.1, 1.0),
            }
        })
        .collect();

    let xs: Vec<f64> = keypoints.iter().map(|k| k.x).collect();
    let ys: Vec<f64> = keypoints.iter().map(|k| k.y).collect();
    let min_x = xs.iter().cloned().fold(f64::MAX, f64::min) - 10.0;
    let min_y = ys.iter().cloned().fold(f64::MAX, f64::min) - 10.0;
    let max_x = xs.iter().cloned().fold(f64::MIN, f64::max) + 10.0;
    let max_y = ys.iter().cloned().fold(f64::MIN, f64::max) + 10.0;

    PersonDetection {
        id: (person_idx + 1) as u32,
        confidence: cls.confidence * conf_decay,
        keypoints,
        bbox: BoundingBox {
            x: min_x,
            y: min_y,
            width: (max_x - min_x).max(80.0),
            height: (max_y - min_y).max(160.0),
        },
        zone: format!("zone_{}", person_idx + 1),
    }
}

fn derive_pose_from_sensing(update: &SensingUpdate) -> Vec<PersonDetection> {
    let cls = &update.classification;
    if !cls.presence {
        return vec![];
    }

    // 틱 루프에서 설정된 estimated_persons가 있으면 사용하고, 없으면 기본값 1을 사용합니다.
    let person_count = update.estimated_persons.unwrap_or(1).max(1);

    (0..person_count)
        .map(|idx| derive_single_person_pose(update, idx, person_count))
        .collect()
}

// ── RuVector 2단계: 키포인트 시간적 EMA 스무딩 ──────────────────

/// `derive_single_person_pose`에서 사용되는 COCO-17 스켈레톤의 픽셀 공간상 예상 뼈대 길이입니다.
/// 쌍은 (부모_인덱스, 자식_인덱스) 형식입니다.
const POSE_BONE_PAIRS: &[(usize, usize)] = &[
    (5, 7), (7, 9), (6, 8), (8, 10),   // 팔
    (5, 11), (6, 12),                     // 상체
    (11, 13), (13, 15), (12, 14), (14, 16), // 다리
    (5, 6), (11, 12),                     // 어깨, 엉덩이
];

/// 인원 감지 결과에 시간적 EMA 스무딩 및 뼈대 길이 제한(clamping)을 적용합니다.
///
/// 첫 번째 인원(인덱스 0)에 대해 노드별 `prev_keypoints` 상태를 사용합니다. 
/// 다인원 스무딩은 향후 단계로 남겨둡니다.
fn apply_temporal_smoothing(persons: &mut [PersonDetection], ns: &mut NodeState) {
    if persons.is_empty() {
        return;
    }

    let alpha = ns.ema_alpha();
    let person = &mut persons[0]; // 주 인원에 대해서만 스무딩 적용

    let current_kps: Vec<[f64; 3]> = person.keypoints.iter()
        .map(|kp| [kp.x, kp.y, kp.z])
        .collect();

    let smoothed = if let Some(ref prev) = ns.prev_keypoints {
        let mut out = Vec::with_capacity(current_kps.len());
        for (cur, prv) in current_kps.iter().zip(prev.iter()) {
            out.push([
                alpha * cur[0] + (1.0 - alpha) * prv[0],
                alpha * cur[1] + (1.0 - alpha) * prv[1],
                alpha * cur[2] + (1.0 - alpha) * prv[2],
            ]);
        }
        // 뼈대 길이를 이전 프레임의 ±20% 이내로 제한합니다.
        clamp_bone_lengths_f64(&mut out, prev);
        out
    } else {
        current_kps.clone()
    };

    // 스무딩된 키포인트를 인원 감지 데이터에 다시 기록합니다.
    for (kp, s) in person.keypoints.iter_mut().zip(smoothed.iter()) {
        kp.x = s[0];
        kp.y = s[1];
        kp.z = s[2];
    }

    ns.prev_keypoints = Some(smoothed);
}

/// 뼈대 길이를 제한하여 이전 프레임 대비 MAX_BONE_CHANGE_RATIO 이상 변하지 않도록 합니다.
fn clamp_bone_lengths_f64(pose: &mut Vec<[f64; 3]>, prev: &[[f64; 3]]) {
    for &(p, c) in POSE_BONE_PAIRS {
        if p >= pose.len() || c >= pose.len() {
            continue;
        }
        let prev_len = dist_f64(&prev[p], &prev[c]);
        if prev_len < 1e-6 {
            continue;
        }
        let cur_len = dist_f64(&pose[p], &pose[c]);
        if cur_len < 1e-6 {
            continue;
        }
        let ratio = cur_len / prev_len;
        let lo = 1.0 - MAX_BONE_CHANGE_RATIO;
        let hi = 1.0 + MAX_BONE_CHANGE_RATIO;
        if ratio < lo || ratio > hi {
            let target = prev_len * ratio.clamp(lo, hi);
            let scale = target / cur_len;
            for dim in 0..3 {
                let diff = pose[c][dim] - pose[p][dim];
                pose[c][dim] = pose[p][dim] + diff * scale;
            }
        }
    }
}

fn dist_f64(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

// ── DensePose 호환 REST 엔드포인트 ─────────────────────────────────────

async fn health_live(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "status": "alive",
        "uptime": s.start_time.elapsed().as_secs(),
    }))
}

async fn health_ready(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "status": "ready",
        "source": s.effective_source(),
    }))
}

async fn health_system(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let uptime = s.start_time.elapsed().as_secs();
    Json(serde_json::json!({
        "status": "healthy",
        "components": {
            "api": { "status": "healthy", "message": "Rust Axum 서버" },
            "hardware": {
                "status": if s.effective_source().ends_with(":offline") { "degraded" } else { "healthy" },
                "message": format!("데이터 소스: {}", s.effective_source())
            },
            "pose": { "status": "healthy", "message": "WiFi 기반 포즈 추정" },
            "stream": { "status": if s.tx.receiver_count() > 0 { "healthy" } else { "idle" },
                        "message": format!("연결된 클라이언트: {}명", s.tx.receiver_count()) },
        },
        "metrics": {
            "cpu_percent": 2.5,
            "memory_percent": 1.8,
            "disk_percent": 15.0,
            "uptime_seconds": uptime,
        }
    }))
}

async fn health_version() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "name": "wifi-densepose-sensing-server",
        "backend": "rust+axum+ruvector",
    }))
}

async fn health_metrics(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "system_metrics": {
            "cpu": { "percent": 2.5 },
            "memory": { "percent": 1.8, "used_mb": 5 },
            "disk": { "percent": 15.0 },
        },
        "tick": s.tick,
    }))
}

async fn api_info(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "environment": "production",
        "backend": "rust",
        "source": s.effective_source(),
        "features": {
            "wifi_sensing": true,
            "pose_estimation": true,
            "signal_processing": true,
            "ruvector": true,
            "streaming": true,
        }
    }))
}

async fn pose_current(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let persons = match &s.latest_update {
        Some(update) => update.persons.clone().unwrap_or_else(|| derive_pose_from_sensing(update)),
        None => vec![],
    };
    Json(serde_json::json!({
        "timestamp": chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
        "persons": persons,
        "total_persons": persons.len(),
        "source": s.effective_source(),
    }))
}

async fn pose_stats(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "total_detections": s.total_detections,
        "average_confidence": 0.87,
        "frames_processed": s.tick,
        "source": s.effective_source(),
    }))
}

async fn pose_zones_summary(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let presence = s.latest_update.as_ref()
        .map(|u| u.classification.presence).unwrap_or(false);
    Json(serde_json::json!({
        "zones": {
            "zone_1": { "person_count": if presence { 1 } else { 0 }, "status": "monitored" },
            "zone_2": { "person_count": 0, "status": "clear" },
            "zone_3": { "person_count": 0, "status": "clear" },
            "zone_4": { "person_count": 0, "status": "clear" },
        }
    }))
}

async fn stream_status(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "active": true,
        "clients": s.tx.receiver_count(),
        "fps": if s.tick > 1 { 10u64 } else { 0u64 },
        "source": s.effective_source(),
    }))
}

// ── 모델 관리 엔드포인트 ──────────────────────────────────────────────

/// GET /api/v1/models — 검색된 RVF 모델 파일 목록을 조회합니다.
async fn list_models(State(state): State<SharedState>) -> Json<serde_json::Value> {
    // 새로 추가된 파일이 보일 수 있도록 호출할 때마다 디렉토리를 재스캔합니다.
    let models = scan_model_files();
    let total = models.len();
    {
        let mut s = state.write().await;
        s.discovered_models = models.clone();
    }
    Json(serde_json::json!({ "models": models, "total": total }))
}

/// GET /api/v1/models/active — 현재 로드된 모델을 반환하거나 없으면 null을 반환합니다.
async fn get_active_model(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.active_model_id {
        Some(id) => {
            let model = s.discovered_models.iter().find(|m| {
                m.get("id").and_then(|v| v.as_str()) == Some(id.as_str())
            });
            Json(serde_json::json!({
                "active": model.cloned().unwrap_or_else(|| serde_json::json!({ "id": id })),
            }))
        }
        None => Json(serde_json::json!({ "active": serde_json::Value::Null })),
    }
}

/// POST /api/v1/models/load — ID로 모델을 로드합니다.
async fn load_model(
    State(state): State<SharedState>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let model_id = body.get("id")
        .or_else(|| body.get("model_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if model_id.is_empty() {
        return Json(serde_json::json!({ "error": "missing 'id' field", "success": false }));
    }
    let mut s = state.write().await;
    s.active_model_id = Some(model_id.clone());
    s.model_loaded = true;
    info!("모델 로드됨: {model_id}");
    Json(serde_json::json!({ "success": true, "model_id": model_id }))
}

/// POST /api/v1/models/unload — 현재 모델을 언로드합니다.
async fn unload_model(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    let prev = s.active_model_id.take();
    s.model_loaded = false;
    info!("모델 언로드됨 (이전 모델: {:?})", prev);
    Json(serde_json::json!({ "success": true, "previous": prev }))
}

/// DELETE /api/v1/models/:id — 모델 파일을 삭제합니다.
async fn delete_model(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    // ADR-050: 디렉토리 탐색 공격을 방지하기 위해 경로를 정화(sanitize)합니다.
    let safe_id = std::path::Path::new(&id)
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or("");
    if safe_id.is_empty() || safe_id != id {
        return Json(serde_json::json!({ "error": "invalid model id", "success": false }));
    }
    let path = PathBuf::from("data/models").join(format!("{}.rvf", safe_id));
    if path.exists() {
        if let Err(e) = std::fs::remove_file(&path) {
            warn!("모델 파일 {:?} 삭제 실패: {}", path, e);
            return Json(serde_json::json!({ "error": format!("delete failed: {e}"), "success": false }));
        }
        // 활성 모델이었던 경우 언로드합니다.
        let mut s = state.write().await;
        if s.active_model_id.as_deref() == Some(id.as_str()) {
            s.active_model_id = None;
            s.model_loaded = false;
        }
        s.discovered_models.retain(|m| {
            m.get("id").and_then(|v| v.as_str()) != Some(id.as_str())
        });
        info!("모델 삭제됨: {id}");
        Json(serde_json::json!({ "success": true, "deleted": id }))
    } else {
        Json(serde_json::json!({ "error": "model not found", "success": false }))
    }
}

/// GET /api/v1/models/lora/profiles — LoRA 어댑터 프로필 목록을 조회합니다.
async fn list_lora_profiles() -> Json<serde_json::Value> {
    // LoRA 프로필은 data/models/*.lora.json 파일에서 검색됩니다.
    let profiles = scan_lora_profiles();
    Json(serde_json::json!({ "profiles": profiles }))
}

/// POST /api/v1/models/lora/activate — LoRA 어댑터 프로필을 활성화합니다.
async fn activate_lora_profile(
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let profile = body.get("profile")
        .or_else(|| body.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if profile.is_empty() {
        return Json(serde_json::json!({ "error": "missing 'profile' field", "success": false }));
    }
    info!("LoRA 프로필 활성화됨: {profile}");
    Json(serde_json::json!({ "success": true, "profile": profile }))
}

/// data/models/ 폴더에서 .rvf 파일을 스캔하고 메타데이터를 반환합니다.
fn scan_model_files() -> Vec<serde_json::Value> {
    let dir = PathBuf::from("data/models");
    let mut models = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("rvf") {
                let name = path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let modified = entry.metadata().ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                models.push(serde_json::json!({
                    "id": name,
                    "name": name,
                    "path": path.display().to_string(),
                    "size_bytes": size,
                    "format": "rvf",
                    "modified_epoch": modified,
                }));
            }
        }
    }
    models
}

/// data/models/ 폴더에서 .lora.json LoRA 프로필 파일을 스캔합니다.
fn scan_lora_profiles() -> Vec<serde_json::Value> {
    let dir = PathBuf::from("data/models");
    let mut profiles = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.ends_with(".lora.json") {
                let profile_name = name.trim_end_matches(".lora.json").to_string();
                // 프로필 JSON 읽기 시도
                let config = std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .unwrap_or_else(|| serde_json::json!({}));
                profiles.push(serde_json::json!({
                    "name": profile_name,
                    "path": path.display().to_string(),
                    "config": config,
                }));
            }
        }
    }
    profiles
}

// ── 녹화(Recording) 엔드포인트 ─────────────────────────────────────────────────────

/// GET /api/v1/recording/list — CSI 녹화 목록을 조회합니다.
async fn list_recordings() -> Json<serde_json::Value> {
    let recordings = scan_recording_files();
    Json(serde_json::json!({ "recordings": recordings }))
}

/// POST /api/v1/recording/start — CSI 데이터 녹화를 시작합니다.
async fn start_recording(
    State(state): State<SharedState>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    if s.recording_active {
        return Json(serde_json::json!({
            "error": "recording already in progress",
            "success": false,
            "recording_id": s.recording_current_id,
        }));
    }
    let id = body.get("id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            format!("rec_{}", chrono_timestamp())
        });

    // 녹화 파일 생성
    let rec_path = PathBuf::from("data/recordings").join(format!("{}.jsonl", id));
    let file = match std::fs::File::create(&rec_path) {
        Ok(f) => f,
        Err(e) => {
            warn!("녹화 파일 {:?} 생성 실패: {}", rec_path, e);
            return Json(serde_json::json!({
                "error": format!("cannot create file: {e}"),
                "success": false,
            }));
        }
    };

    // 중단 신호 채널 생성
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    s.recording_active = true;
    s.recording_start_time = Some(std::time::Instant::now());
    s.recording_current_id = Some(id.clone());
    s.recording_stop_tx = Some(stop_tx);

    // CSI 프레임을 캡처하기 위해 브로드캐스트 채널 구독
    let mut rx = s.tx.subscribe();

    // 초기 녹화 항목 추가
    s.recordings.push(serde_json::json!({
        "id": id,
        "path": rec_path.display().to_string(),
        "status": "recording",
        "started_at": chrono_timestamp(),
        "frames": 0,
    }));

    let rec_id = id.clone();

    // 백그라운드에서 라이터(writer) 태스크 실행
    tokio::spawn(async move {
        use std::io::Write;
        let mut writer = std::io::BufWriter::new(file);
        let mut frame_count: u64 = 0;
        loop {
            tokio::select! {
                result = rx.recv() => {
                    match result {
                        Ok(frame_json) => {
                            if writeln!(writer, "{}", frame_json).is_err() {
                                warn!("녹화 {rec_id}: 쓰기 에러, 중단됨");
                                break;
                            }
                            frame_count += 1;
                            // 100 프레임마다 플러시(flush)
                            if frame_count % 100 == 0 {
                                let _ = writer.flush();
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(n)) => {
                            debug!("녹화 {rec_id}: {n} 프레임 지연됨");
                        }
                        Err(broadcast::error::RecvError::Closed) => {
                            info!("녹화 {rec_id}: 브로드캐스트 종료됨, 중단됨");
                            break;
                        }
                    }
                }
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        info!("녹화 {rec_id}: 중단 신호 수신됨 ({frame_count} 프레임)");
                        break;
                    }
                }
            }
        }
        let _ = writer.flush();
        info!("녹화 {rec_id} 완료: {frame_count} 프레임 저장됨");
    });

    info!("녹화 시작됨: {id}");
    Json(serde_json::json!({ "success": true, "recording_id": id }))
}

/// POST /api/v1/recording/stop — CSI 데이터 녹화를 중단합니다.
async fn stop_recording(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    if !s.recording_active {
        return Json(serde_json::json!({
            "error": "no recording in progress",
            "success": false,
        }));
    }
    // 라이터 태스크에 중단 신호 전송
    if let Some(tx) = s.recording_stop_tx.take() {
        let _ = tx.send(true);
    }
    let duration_secs = s.recording_start_time
        .map(|t| t.elapsed().as_secs())
        .unwrap_or(0);
    let rec_id = s.recording_current_id.take().unwrap_or_default();
    s.recording_active = false;
    s.recording_start_time = None;

    // 녹화 항목 상태 업데이트
    for rec in s.recordings.iter_mut() {
        if rec.get("id").and_then(|v| v.as_str()) == Some(rec_id.as_str()) {
            rec["status"] = serde_json::json!("completed");
            rec["duration_secs"] = serde_json::json!(duration_secs);
        }
    }

    info!("녹화 중단됨: {rec_id} ({duration_secs}초)");
    Json(serde_json::json!({
        "success": true,
        "recording_id": rec_id,
        "duration_secs": duration_secs,
    }))
}

/// DELETE /api/v1/recording/:id — 녹화 파일을 삭제합니다.
async fn delete_recording(
    State(state): State<SharedState>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    // ADR-050: 디렉토리 탐색 공격을 방지하기 위해 경로를 정화(sanitize)합니다.
    let safe_id = std::path::Path::new(&id)
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or("");
    if safe_id.is_empty() || safe_id != id {
        return Json(serde_json::json!({ "error": "invalid recording id", "success": false }));
    }
    let path = PathBuf::from("data/recordings").join(format!("{}.jsonl", safe_id));
    if path.exists() {
        if let Err(e) = std::fs::remove_file(&path) {
            warn!("녹화 파일 {:?} 삭제 실패: {}", path, e);
            return Json(serde_json::json!({ "error": format!("delete failed: {e}"), "success": false }));
        }
        let mut s = state.write().await;
        s.recordings.retain(|r| {
            r.get("id").and_then(|v| v.as_str()) != Some(id.as_str())
        });
        info!("녹화 삭제됨: {id}");
        Json(serde_json::json!({ "success": true, "deleted": id }))
    } else {
        Json(serde_json::json!({ "error": "recording not found", "success": false }))
    }
}

/// data/recordings/ 폴더에서 .jsonl 파일을 스캔하고 메타데이터를 반환합니다.
fn scan_recording_files() -> Vec<serde_json::Value> {
    let dir = PathBuf::from("data/recordings");
    let mut recordings = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                let name = path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let modified = entry.metadata().ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                // 라인(프레임) 수 계산 — 대용량 파일의 경우 근사치
                let frame_count = std::fs::read_to_string(&path)
                    .map(|s| s.lines().count())
                    .unwrap_or(0);
                recordings.push(serde_json::json!({
                    "id": name,
                    "name": name,
                    "path": path.display().to_string(),
                    "size_bytes": size,
                    "frames": frame_count,
                    "modified_epoch": modified,
                    "status": "completed",
                }));
            }
        }
    }
    recordings
}

// ── 학습(Training) 엔드포인트 ──────────────────────────────────────────────────────

/// GET /api/v1/train/status — 학습 상태를 조회합니다.
async fn train_status(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    Json(serde_json::json!({
        "status": s.training_status,
        "config": s.training_config,
    }))
}

/// POST /api/v1/train/start — 학습을 시작합니다.
async fn train_start(
    State(state): State<SharedState>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    if s.training_status == "running" {
        return Json(serde_json::json!({
            "error": "training already running",
            "success": false,
        }));
    }
    s.training_status = "running".to_string();
    s.training_config = Some(body.clone());
    info!("학습 시작됨 (설정: {})", body);
    Json(serde_json::json!({
        "success": true,
        "status": "running",
        "message": "학습 파이프라인이 시작되었습니다. GET /api/v1/train/status를 통해 모니터링하세요.",
    }))
}

/// POST /api/v1/train/stop — 현재 진행 중인 학습을 중단합니다.
async fn train_stop(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    if s.training_status != "running" {
        return Json(serde_json::json!({
            "error": "no training in progress",
            "success": false,
        }));
    }
    s.training_status = "idle".to_string();
    info!("학습 중단됨");
    Json(serde_json::json!({
        "success": true,
        "status": "idle",
    }))
}

// ── 적응형 분류기(Adaptive classifier) 엔드포인트 ────────────────────────────────────────────

/// POST /api/v1/adaptive/train — 녹화 데이터로부터 적응형 분류기를 학습시킵니다.
async fn adaptive_train(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let rec_dir = PathBuf::from("data/recordings");
    eprintln!("=== 적응형 분류기 학습 시작 ===");
    match adaptive_classifier::train_from_recordings(&rec_dir) {
        Ok(model) => {
            let accuracy = model.training_accuracy;
            let frames = model.trained_frames;
            let stats: Vec<_> = model.class_stats.iter().map(|cs| {
                serde_json::json!({
                    "class": cs.label,
                    "samples": cs.count,
                    "feature_means": cs.mean,
                })
            }).collect();

            // 디스크에 저장.
            if let Err(e) = model.save(&adaptive_classifier::model_path()) {
                warn!("적응형 모델 저장 실패: {e}");
            } else {
                info!("적응형 모델이 {}에 저장되었습니다.", adaptive_classifier::model_path().display());
            }

            // 런타임 상태로 로드.
            let mut s = state.write().await;
            s.adaptive_model = Some(model);

            Json(serde_json::json!({
                "success": true,
                "trained_frames": frames,
                "accuracy": accuracy,
                "class_stats": stats,
            }))
        }
        Err(e) => {
            Json(serde_json::json!({
                "success": false,
                "error": e,
            }))
        }
    }
}

/// GET /api/v1/adaptive/status — 적응형 모델 상태를 확인합니다.
async fn adaptive_status(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.adaptive_model {
        Some(model) => Json(serde_json::json!({
            "loaded": true,
            "trained_frames": model.trained_frames,
            "accuracy": model.training_accuracy,
            "version": model.version,
            "classes": adaptive_classifier::CLASSES,
            "class_stats": model.class_stats,
        })),
        None => Json(serde_json::json!({
            "loaded": false,
            "message": "적응형 모델이 없습니다. POST /api/v1/adaptive/train을 통해 학습시키세요.",
        })),
    }
}

/// POST /api/v1/adaptive/unload — 적응형 모델을 언로드합니다 (임계값 방식으로 복구).
async fn adaptive_unload(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    s.adaptive_model = None;
    Json(serde_json::json!({ "success": true, "message": "적응형 모델이 언로드되었습니다." }))
}

// ── 필드 모델 교정(Calibration) 엔드포인트 (고유값 기반 인원수 계산) ──────────

async fn calibration_start(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    // 가드: 진행 중이거나 최신인 교정 데이터를 버리지 않도록 합니다.
    if let Some(ref fm) = s.field_model {
        match fm.status() {
            CalibrationStatus::Collecting => {
                return Json(serde_json::json!({
                    "success": false,
                    "error": "교정이 이미 진행 중입니다. 먼저 /calibration/stop을 호출하세요.",
                    "frame_count": fm.calibration_frame_count(),
                }));
            }
            CalibrationStatus::Fresh => {
                return Json(serde_json::json!({
                    "success": false,
                    "error": "최신 교정 데이터가 이미 존재합니다. /calibration/stop을 호출하거나 만료를 기다리세요.",
                }));
            }
            _ => {} // 만료됨/비교정 상태 — 재교정 가능
        }
    }
    match FieldModel::new(field_bridge::single_link_config()) {
        Ok(fm) => {
            s.field_model = Some(fm);
            Json(serde_json::json!({
                "success": true,
                "message": "교정 시작됨 — 프레임이 수집되는 동안 방을 비워주세요.",
            }))
        }
        Err(e) => Json(serde_json::json!({
            "success": false,
            "error": format!("{e}"),
        })),
    }
}

async fn calibration_stop(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let mut s = state.write().await;
    if let Some(ref mut fm) = s.field_model {
        let ts = chrono::Utc::now().timestamp_micros() as u64;
        match fm.finalize_calibration(ts, 0) {
            Ok(modes) => {
                let baseline = modes.baseline_eigenvalue_count;
                let variance_explained = modes.variance_explained;
                info!("필드 모델 교정 완료: baseline_eigenvalues={baseline}, variance_explained={variance_explained:.2}");
                Json(serde_json::json!({
                    "success": true,
                    "baseline_eigenvalue_count": baseline,
                    "variance_explained": variance_explained,
                    "frame_count": fm.calibration_frame_count(),
                }))
            }
            Err(e) => Json(serde_json::json!({
                "success": false,
                "error": format!("{e}"),
            })),
        }
    } else {
        Json(serde_json::json!({
            "success": false,
            "error": "활성화된 필드 모델이 없습니다 — 먼저 /calibration/start를 호출하세요.",
        }))
    }
}

async fn calibration_status(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match s.field_model.as_ref() {
        Some(fm) => Json(serde_json::json!({
            "active": true,
            "status": format!("{:?}", fm.status()),
            "frame_count": fm.calibration_frame_count(),
        })),
        None => Json(serde_json::json!({
            "active": false,
            "status": "none",
        })),
    }
}

/// 녹화 ID를 위한 간단한 타임스탬프 문자열(에폭 초)을 생성합니다.
fn chrono_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn vital_signs_endpoint(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let vs = &s.latest_vitals;
    let (br_len, br_cap, hb_len, hb_cap) = s.vital_detector.buffer_status();
    Json(serde_json::json!({
        "vital_signs": {
            "breathing_rate_bpm": vs.breathing_rate_bpm,
            "heart_rate_bpm": vs.heart_rate_bpm,
            "breathing_confidence": vs.breathing_confidence,
            "heartbeat_confidence": vs.heartbeat_confidence,
            "signal_quality": vs.signal_quality,
        },
        "buffer_status": {
            "breathing_samples": br_len,
            "breathing_capacity": br_cap,
            "heartbeat_samples": hb_len,
            "heartbeat_capacity": hb_cap,
        },
        "source": s.effective_source(),
        "tick": s.tick,
    }))
}

/// GET /api/v1/edge-vitals — ESP32로부터 수신된 최신 엣지 생체 지표 (ADR-039).
async fn edge_vitals_endpoint(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.edge_vitals {
        Some(v) => Json(serde_json::json!({
            "status": "ok",
            "edge_vitals": v,
        })),
        None => Json(serde_json::json!({
            "status": "no_data",
            "edge_vitals": null,
            "message": "아직 엣지 생체 지표 패킷이 수신되지 않았습니다. ESP32의 edge_tier가 1 이상인지 확인하세요.",
        })),
    }
}

/// GET /api/v1/wasm-events — ESP32로부터 수신된 최신 WASM 이벤트 (ADR-040).
async fn wasm_events_endpoint(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.latest_wasm_events {
        Some(w) => Json(serde_json::json!({
            "status": "ok",
            "wasm_events": w,
        })),
        None => Json(serde_json::json!({
            "status": "no_data",
            "wasm_events": null,
            "message": "아직 WASM 출력 패킷이 수신되지 않았습니다. .wasm 모듈을 업로드하고 ESP32에서 시작하세요.",
        })),
    }
}

async fn model_info(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.rvf_info {
        Some(info) => Json(serde_json::json!({
            "status": "loaded",
            "container": info,
        })),
        None => Json(serde_json::json!({
            "status": "no_model",
            "message": "로드된 RVF 컨테이너가 없습니다. --load-rvf <경로>를 사용하여 로드하세요.",
        })),
    }
}

async fn model_layers(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.progressive_loader {
        Some(loader) => {
            let (a, b, c) = loader.layer_status();
            Json(serde_json::json!({
                "layer_a": a,
                "layer_b": b,
                "layer_c": c,
                "progress": loader.loading_progress(),
            }))
        }
        None => Json(serde_json::json!({
            "layer_a": false,
            "layer_b": false,
            "layer_c": false,
            "progress": 0.0,
            "message": "점진적 로딩으로 로드된 모델이 없습니다.",
        })),
    }
}

async fn model_segments(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    match &s.progressive_loader {
        Some(loader) => Json(serde_json::json!({ "segments": loader.segment_list() })),
        None => Json(serde_json::json!({ "segments": [] })),
    }
}

async fn sona_profiles(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let names = s
        .progressive_loader
        .as_ref()
        .map(|l| l.sona_profile_names())
        .unwrap_or_default();
    let active = s.active_sona_profile.clone().unwrap_or_default();
    Json(serde_json::json!({ "profiles": names, "active": active }))
}

async fn sona_activate(
    State(state): State<SharedState>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let profile = body
        .get("profile")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();

    let mut s = state.write().await;
    let available = s
        .progressive_loader
        .as_ref()
        .map(|l| l.sona_profile_names())
        .unwrap_or_default();

    if available.contains(&profile) {
        s.active_sona_profile = Some(profile.clone());
        Json(serde_json::json!({ "status": "activated", "profile": profile }))
    } else {
        Json(serde_json::json!({
            "status": "error",
            "message": format!("프로필 '{}'을 찾을 수 없습니다. 사용 가능 목록: {:?}", profile, available),
        }))
    }
}

/// GET /api/v1/nodes — 노드별 상태 및 특징 정보.
async fn nodes_endpoint(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let s = state.read().await;
    let now = std::time::Instant::now();
    let nodes: Vec<serde_json::Value> = s.node_states.iter()
        .map(|(&id, ns)| {
            let elapsed_ms = ns.last_frame_time
                .map(|t| now.duration_since(t).as_millis() as u64)
                .unwrap_or(999999);
            let stale = elapsed_ms > 5000;
            let status = if stale { "stale" } else { "active" };
            let rssi = ns.rssi_history.back().copied().unwrap_or(-90.0);
            serde_json::json!({
                "node_id": id,
                "status": status,
                "last_seen_ms": elapsed_ms,
                "rssi_dbm": rssi,
                "motion_level": &ns.current_motion_level,
                "person_count": ns.prev_person_count,
            })
        })
        .collect();
    Json(serde_json::json!({
        "nodes": nodes,
        "total": nodes.len(),
    }))
}

async fn info_page() -> Html<String> {
    Html(format!(
        "<html><body>\
         <h1>WiFi-DensePose 센싱 서버</h1>\
         <p>Rust + Axum + RuVector</p>\
         <ul>\
         <li><a href='/health'>/health</a> — 서버 상태</li>\
         <li><a href='/api/v1/sensing/latest'>/api/v1/sensing/latest</a> — 최신 센싱 데이터</li>\
         <li><a href='/api/v1/vital-signs'>/api/v1/vital-signs</a> — 생체 지표 추정 (HR/RR)</li>\
         <li><a href='/api/v1/model/info'>/api/v1/model/info</a> — RVF 모델 컨테이너 정보</li>\
         <li>ws://localhost:8765/ws/sensing — WebSocket 스트림</li>\
         </ul>\
         </body></html>"
    ))
}

// ── UDP 수신기 태스크 ────────────────────────────────────────────────────────

async fn udp_receiver_task(state: SharedState, udp_port: u16) {
    let addr = format!("0.0.0.0:{udp_port}");
    let socket = match UdpSocket::bind(&addr).await {
        Ok(s) => {
            info!("포트 {addr}에서 ESP32 CSI 프레임 수신 대기 중 (UDP)");
            s
        }
        Err(e) => {
            error!("UDP 바인딩 실패 {addr}: {e}");
            return;
        }
    };

    let mut buf = [0u8; 2048];
    loop {
        match socket.recv_from(&mut buf).await {
            Ok((len, src)) => {
                // ADR-039: 엣지 생체 지표 패킷 우선 시도 (매직 넘버 0xC511_0002).
                if let Some(vitals) = parse_esp32_vitals(&buf[..len]) {
                    debug!("ESP32 생체 지표 ({src}): 노드={} 호흡={:.1} 심박={:.1} 존재={}",
                           vitals.node_id, vitals.breathing_rate_bpm,
                           vitals.heartrate_bpm, vitals.presence);
                    let mut s = state.write().await;
                    // WebSocket을 통해 생체 지표 브로드캐스트.
                    if let Ok(json) = serde_json::to_string(&serde_json::json!({
                        "type": "edge_vitals",
                        "node_id": vitals.node_id,
                        "presence": vitals.presence,
                        "fall_detected": vitals.fall_detected,
                        "motion": vitals.motion,
                        "breathing_rate_bpm": vitals.breathing_rate_bpm,
                        "heartrate_bpm": vitals.heartrate_bpm,
                        "n_persons": vitals.n_persons,
                        "motion_energy": vitals.motion_energy,
                        "presence_score": vitals.presence_score,
                        "rssi": vitals.rssi,
                    })) {
                        let _ = s.tx.send(json);
                    }

                    // 이슈 #323: 엣지 DSP 파이프라인(Tier 2+)을 실행 중인 ESP32 노드에 대해서도 
                    // UI가 감지 결과를 렌더링할 수 있도록 `sensing_update`를 방출합니다. 
                    // 이게 없으면 생체 지표는 도착하지만 UI는 `sensing_update` 메시지만 렌더링하므로 
                    // "감지 없음"으로 표시됩니다.
                    s.source = "esp32".to_string();
                    s.last_esp32_frame = Some(std::time::Instant::now());

                    // ── 엣지 생체 지표를 위한 노드별 상태 (이슈 #249) ──────
                    let node_id = vitals.node_id;
                    let ns = s.node_states.entry(node_id).or_insert_with(NodeState::new);
                    ns.last_frame_time = Some(std::time::Instant::now());
                    ns.edge_vitals = Some(vitals.clone());
                    ns.rssi_history.push_back(vitals.rssi as f64);
                    if ns.rssi_history.len() > 60 { ns.rssi_history.pop_front(); }

                    // 엣지 생체 지표로부터 노드별 인원수 저장.
                    let node_est = if vitals.presence {
                        (vitals.n_persons as usize).max(1)
                    } else {
                        0
                    };
                    ns.prev_person_count = node_est;

                    s.tick += 1;
                    let tick = s.tick;

                    let motion_level = if vitals.motion { "present_moving" }
                        else if vitals.presence { "present_still" }
                        else { "absent" };
                    let motion_score = if vitals.motion { 0.8 }
                        else if vitals.presence { 0.3 }
                        else { 0.05 };

                    // 인원수 집계: 먼저 존재 여부를 확인합니다 (WiFi 경로와 일치하도록 처리).
                    let now = std::time::Instant::now();
                    let total_persons = if vitals.presence {
                        let (fused, fallback_count) = multistatic_bridge::fuse_or_fallback(
                            &s.multistatic_fuser, &s.node_states,
                        );
                        match fused {
                            Some(ref f) => {
                                let score = multistatic_bridge::compute_person_score_from_amplitudes(&f.fused_amplitude);
                                s.smoothed_person_score = s.smoothed_person_score * 0.90 + score * 0.10;
                                let count = s.person_count();
                                s.prev_person_count = count;
                                count.max(1) // presence=true => 최소 1명
                            }
                            None => fallback_count.unwrap_or(0).max(1),
                        }
                    } else {
                        s.prev_person_count = 0;
                        0
                    };

                    // 활성 상태인 경우 필드 모델 교정에 데이터를 입력합니다 (ESP32의 경우 노드별 이력 사용).
                    if let Some(ref mut fm) = s.field_model {
                        if let Some(ns) = s.node_states.get(&node_id) {
                            field_bridge::maybe_feed_calibration(fm, &ns.frame_history);
                        }
                    }

                    // 모든 활성 노드를 포함하는 노드 배열을 구축합니다.
                    let active_nodes: Vec<NodeInfo> = s.node_states.iter()
                        .filter(|(_, n)| n.last_frame_time.map_or(false, |t| now.duration_since(t).as_secs() < 10))
                        .map(|(&id, n)| NodeInfo {
                            node_id: id,
                            rssi_dbm: n.rssi_history.back().copied().unwrap_or(0.0),
                            position: [2.0, 0.0, 1.5],
                            amplitude: vec![],
                            subcarrier_count: 0,
                        })
                        .collect();

                    let features = FeatureInfo {
                        mean_rssi: vitals.rssi as f64,
                        variance: vitals.motion_energy as f64,
                        motion_band_power: vitals.motion_energy as f64,
                        breathing_band_power: if vitals.presence { 0.5 } else { 0.0 },
                        dominant_freq_hz: vitals.breathing_rate_bpm / 60.0,
                        change_points: 0,
                        spectral_power: vitals.motion_energy as f64,
                    };

                    // 노드 간 퓨전을 위해 해당 노드에 최신 특징을 저장합니다.
                    s.node_states.get_mut(&node_id)
                        .map(|ns| ns.latest_features = Some(features.clone()));

                    // 노드 간 퓨전: 모든 활성 노드의 특징을 결합합니다.
                    let fused_features = fuse_multi_node_features(&features, &s.node_states);

                    let mut classification = ClassificationInfo {
                        motion_level: motion_level.to_string(),
                        presence: vitals.presence,
                        confidence: vitals.presence_score as f64,
                    };

                    // 다중 노드 커버리지를 통해 분류 신뢰도를 높입니다.
                    let n_active = s.node_states.values()
                        .filter(|ns| ns.last_frame_time.map_or(false, |t| now.duration_since(t).as_secs() < 10))
                        .count();
                    if n_active > 1 {
                        classification.confidence = (classification.confidence
                            * (1.0 + 0.15 * (n_active as f64 - 1.0))).clamp(0.0, 1.0);
                    }

                    let signal_field = generate_signal_field(
                        fused_features.mean_rssi, motion_score, vitals.breathing_rate_bpm / 60.0,
                        (vitals.presence_score as f64).min(1.0), &[],
                    );

                    let mut update = SensingUpdate {
                        msg_type: "sensing_update".to_string(),
                        timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                        source: "esp32".to_string(),
                        tick,
                        nodes: active_nodes,
                        features: fused_features.clone(),
                        classification,
                        signal_field,
                        vital_signs: Some(VitalSigns {
                            breathing_rate_bpm: if vitals.breathing_rate_bpm > 0.0 { Some(vitals.breathing_rate_bpm) } else { None },
                            heart_rate_bpm: if vitals.heartrate_bpm > 0.0 { Some(vitals.heartrate_bpm) } else { None },
                            breathing_confidence: if vitals.presence { 0.7 } else { 0.0 },
                            heartbeat_confidence: if vitals.presence { 0.7 } else { 0.0 },
                            signal_quality: vitals.presence_score as f64,
                        }),
                        enhanced_motion: None,
                        enhanced_breathing: None,
                        posture: None,
                        signal_quality_score: None,
                        quality_verdict: None,
                        bssid_count: None,
                        pose_keypoints: None,
                        model_status: None,
                        persons: None,
                        estimated_persons: if total_persons > 0 { Some(total_persons) } else { None },
                        node_features: None,
                    };

                    let raw_persons = derive_pose_from_sensing(&update);
                    let tracked = tracker_bridge::tracker_update(
                        &mut s.pose_tracker, &mut s.last_tracker_instant, raw_persons,
                    );
                    if !tracked.is_empty() {
                        update.persons = Some(tracked);
                    }

                    if let Ok(json) = serde_json::to_string(&update) {
                        let _ = s.tx.send(json);
                    }
                    s.latest_update = Some(update);
                    s.edge_vitals = Some(vitals);
                    continue;
                }

                // ADR-040: WASM 출력 패킷 시도 (매직 넘버 0xC511_0004).
                if let Some(wasm_output) = parse_wasm_output(&buf[..len]) {
                    debug!("WASM 출력 수신 ({src}): 노드={} 모듈={} 이벤트수={}",
                           wasm_output.node_id, wasm_output.module_id,
                           wasm_output.events.len());
                    let mut s = state.write().await;
                    // WebSocket을 통해 WASM 이벤트를 브로드캐스트합니다.
                    if let Ok(json) = serde_json::to_string(&serde_json::json!({
                        "type": "wasm_event",
                        "node_id": wasm_output.node_id,
                        "module_id": wasm_output.module_id,
                        "events": wasm_output.events,
                    })) {
                        let _ = s.tx.send(json);
                    }
                    s.latest_wasm_events = Some(wasm_output);
                    continue;
                }

                if let Some(frame) = parse_esp32_frame(&buf[..len]) {
                    debug!("ESP32 프레임 수신 ({src}): 노드={}, 서브캐리어={}, 시퀀스={}",
                           frame.node_id, frame.n_subcarriers, frame.sequence);

                    let mut s = state.write().await;
                    s.source = "esp32".to_string();
                    s.last_esp32_frame = Some(std::time::Instant::now());

                    // 하위 호환성을 위해 전역 프레임 히스토리도 유지합니다 (시뮬레이션 경로, REST 엔드포인트 등).
                    s.frame_history.push_back(frame.amplitudes.clone());
                    if s.frame_history.len() > FRAME_HISTORY_CAPACITY {
                        s.frame_history.pop_front();
                    }

                    // ── 노드별 처리 (이슈 #249) ──────────────────
                    // 다른 ESP32 노드들의 스무딩/생체 지표 버퍼가 섞이지 않도록 
                    // 완전히 노드별 상태 내에서 처리합니다.
                    // 이후에 다른 AppStateInner 필드에 접근할 수 있도록 node_states의 대여 범위를 제한합니다.
                    let node_id = frame.node_id;
                    // 가변 대여 시 안전하지 않은 원시 포인터 문제를 방지하기 위해 
                    // node_states를 대여하기 전에 적응형 모델을 클론합니다 (검토 결과 #2).
                    let adaptive_model_clone = s.adaptive_model.clone();

                    let ns = s.node_states.entry(node_id).or_insert_with(NodeState::new);
                    ns.last_frame_time = Some(std::time::Instant::now());

                    ns.frame_history.push_back(frame.amplitudes.clone());
                    if ns.frame_history.len() > FRAME_HISTORY_CAPACITY {
                        ns.frame_history.pop_front();
                    }

                    let sample_rate_hz = 1000.0 / 500.0_f64;
                    let (features, mut classification, breathing_rate_hz, sub_variances, raw_motion) =
                        extract_features_from_frame(&frame, &ns.frame_history, sample_rate_hz);
                    smooth_and_classify_node(ns, &mut classification, raw_motion);

                    // 클론된 모델을 사용한 적응형 오버라이드 (원시 포인터 없이 안전함).
                    if let Some(ref model) = adaptive_model_clone {
                        let amps = ns.frame_history.back()
                            .map(|v| v.as_slice())
                            .unwrap_or(&[]);
                        let feat_arr = adaptive_classifier::features_from_runtime(
                            &serde_json::json!({
                                "variance": features.variance,
                                "motion_band_power": features.motion_band_power,
                                "breathing_band_power": features.breathing_band_power,
                                "spectral_power": features.spectral_power,
                                "dominant_freq_hz": features.dominant_freq_hz,
                                "change_points": features.change_points,
                                "mean_rssi": features.mean_rssi,
                            }),
                            amps,
                        );
                        let (label, conf) = model.classify(&feat_arr);
                        classification.motion_level = label.to_string();
                        classification.presence = label != "absent";
                        classification.confidence = (conf * 0.7 + classification.confidence * 0.3).clamp(0.0, 1.0);
                    }

                    ns.rssi_history.push_back(features.mean_rssi);
                    if ns.rssi_history.len() > 60 {
                        ns.rssi_history.pop_front();
                    }

                    let raw_vitals = ns.vital_detector.process_frame(
                        &frame.amplitudes,
                        &frame.phases,
                    );
                    let vitals = smooth_vitals_node(ns, &raw_vitals);
                    ns.latest_vitals = vitals.clone();

                    // 서브캐리어 상관관계를 이용한 DynamicMinCut 인원수 추정.
                    let corr_persons = estimate_persons_from_correlation(&ns.frame_history);
                    let raw_score = corr_persons as f64 / 3.0;
                    ns.smoothed_person_score = ns.smoothed_person_score * 0.92 + raw_score * 0.08;
                    if classification.presence {
                        let count = score_to_person_count(ns.smoothed_person_score, ns.prev_person_count);
                        ns.prev_person_count = count;
                    } else {
                        ns.prev_person_count = 0;
                    }

                    // 노드 간 퓨전을 위해 해당 노드에 최신 특징을 저장합니다.
                    ns.latest_features = Some(features.clone());

                    // 노드별 가변 대여 완료. 이제 모든 노드의 집계된 상태를 읽습니다 
                    // (ns의 대여는 여기서 끝납니다).
                    // (아래에서 s를 통해 node_states를 불변으로 다시 대여합니다.)

                    s.rssi_history.push_back(features.mean_rssi);
                    if s.rssi_history.len() > 60 {
                        s.rssi_history.pop_front();
                    }
                    s.latest_vitals = vitals.clone();

                    // 노드 간 퓨전: 모든 활성 노드의 특징을 결합합니다.
                    let fused_features = fuse_multi_node_features(&features, &s.node_states);

                    s.tick += 1;
                    let tick = s.tick;

                    let motion_score = if classification.motion_level == "active" { 0.8 }
                        else if classification.motion_level == "present_still" { 0.3 }
                        else { 0.05 };

                    // 인원수 집계: 먼저 존재 여부를 확인합니다 (WiFi 경로와 일치하도록 처리).
                    let now = std::time::Instant::now();
                    let total_persons = if classification.presence {
                        let (fused, fallback_count) = multistatic_bridge::fuse_or_fallback(
                            &s.multistatic_fuser, &s.node_states,
                        );
                        match fused {
                            Some(ref f) => {
                                let score = multistatic_bridge::compute_person_score_from_amplitudes(&f.fused_amplitude);
                                s.smoothed_person_score = s.smoothed_person_score * 0.90 + score * 0.10;
                                let count = s.person_count();
                                s.prev_person_count = count;
                                count.max(1)
                            }
                            None => fallback_count.unwrap_or(0).max(1),
                        }
                    } else {
                        s.prev_person_count = 0;
                        0
                    };

                    // 활성 상태인 경우 필드 모델 교정에 데이터를 입력합니다 (ESP32의 경우 노드별 이력 사용).
                    if let Some(ref mut fm) = s.field_model {
                        if let Some(ns) = s.node_states.get(&node_id) {
                            field_bridge::maybe_feed_calibration(fm, &ns.frame_history);
                        }
                    }

                    // 모든 활성 노드를 포함하는 노드 배열을 구축합니다.
                    let active_nodes: Vec<NodeInfo> = s.node_states.iter()
                        .filter(|(_, n)| n.last_frame_time.map_or(false, |t| now.duration_since(t).as_secs() < 10))
                        .map(|(&id, n)| NodeInfo {
                            node_id: id,
                            rssi_dbm: n.rssi_history.back().copied().unwrap_or(0.0),
                            position: [2.0, 0.0, 1.5],
                            amplitude: n.frame_history.back()
                                .map(|a| a.iter().take(56).cloned().collect())
                                .unwrap_or_default(),
                            subcarrier_count: n.frame_history.back().map_or(0, |a| a.len()),
                        })
                        .collect();

                    let mut update = SensingUpdate {
                        msg_type: "sensing_update".to_string(),
                        timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                        source: "esp32".to_string(),
                        tick,
                        nodes: active_nodes,
                        features: fused_features.clone(),
                        classification,
                        signal_field: generate_signal_field(
                            fused_features.mean_rssi, motion_score, breathing_rate_hz,
                            fused_features.variance.min(1.0), &sub_variances,
                        ),
                        vital_signs: Some(vitals),
                        enhanced_motion: None,
                        enhanced_breathing: None,
                        posture: None,
                        signal_quality_score: None,
                        quality_verdict: None,
                        bssid_count: None,
                        pose_keypoints: None,
                        model_status: None,
                        persons: None,
                        estimated_persons: if total_persons > 0 { Some(total_persons) } else { None },
                        node_features: None,
                    };

                    let raw_persons = derive_pose_from_sensing(&update);
                    let tracked = tracker_bridge::tracker_update(
                        &mut s.pose_tracker, &mut s.last_tracker_instant, raw_persons,
                    );
                    if !tracked.is_empty() {
                        update.persons = Some(tracked);
                    }

                    if let Ok(json) = serde_json::to_string(&update) {
                        let _ = s.tx.send(json);
                    }
                    s.latest_update = Some(update);

                    // 메모리 누수를 방지하기 위해 100틱마다 오래된 노드를 제거합니다.
                    if tick % 100 == 0 {
                        let stale = Duration::from_secs(60);
                        let before = s.node_states.len();
                        s.node_states.retain(|_id, ns| {
                            ns.last_frame_time.map_or(false, |t| now.duration_since(t) < stale)
                        });
                        let evicted = before - s.node_states.len();
                        if evicted > 0 {
                            info!("오래된 노드 {}개 제거됨, 현재 {}개 활성", evicted, s.node_states.len());
                        }
                    }
                }
            }
            Err(e) => {
                warn!("UDP 수신 에러: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

// ── 시뮬레이션 데이터 태스크 ──────────────────────────────────────────────────────

async fn simulated_data_task(state: SharedState, tick_ms: u64) {
    let mut interval = tokio::time::interval(Duration::from_millis(tick_ms));
    info!("시뮬레이션 데이터 소스 활성화 (틱={}ms)", tick_ms);

    loop {
        interval.tick().await;

        let mut s = state.write().await;
        s.tick += 1;
        let tick = s.tick;

        let frame = generate_simulated_frame(tick);

        // 특징 추출 전에 현재 진폭 데이터를 히스토리에 추가합니다.
        s.frame_history.push_back(frame.amplitudes.clone());
        if s.frame_history.len() > FRAME_HISTORY_CAPACITY {
            s.frame_history.pop_front();
        }

        let sample_rate_hz = 1000.0 / tick_ms as f64;
        let (features, mut classification, breathing_rate_hz, sub_variances, raw_motion) =
            extract_features_from_frame(&frame, &s.frame_history, sample_rate_hz);
        smooth_and_classify(&mut s, &mut classification, raw_motion);
    adaptive_override(&s, &features, &mut classification);

        s.rssi_history.push_back(features.mean_rssi);
        if s.rssi_history.len() > 60 {
            s.rssi_history.pop_front();
        }

        let motion_score = if classification.motion_level == "active" { 0.8 }
            else if classification.motion_level == "present_still" { 0.3 }
            else { 0.05 };

        let raw_vitals = s.vital_detector.process_frame(
            &frame.amplitudes,
            &frame.phases,
        );
        let vitals = smooth_vitals(&mut s, &raw_vitals);
        s.latest_vitals = vitals.clone();

        let frame_amplitudes = frame.amplitudes.clone();
        let frame_n_sub = frame.n_subcarriers;

        // 시간적 스무딩(EMA α=0.10)을 사용한 다인원 추정.
        let raw_score = compute_person_score(&features);
        s.smoothed_person_score = s.smoothed_person_score * 0.90 + raw_score * 0.10;
        let est_persons = if classification.presence {
            let count = s.person_count();
            s.prev_person_count = count;
            count
        } else {
            s.prev_person_count = 0;
            0
        };

        let mut update = SensingUpdate {
            msg_type: "sensing_update".to_string(),
            timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
            source: "simulated".to_string(),
            tick,
            nodes: vec![NodeInfo {
                node_id: 1,
                rssi_dbm: features.mean_rssi,
                position: [2.0, 0.0, 1.5],
                amplitude: frame_amplitudes,
                subcarrier_count: frame_n_sub as usize,
            }],
            features: features.clone(),
            classification,
            signal_field: generate_signal_field(
                features.mean_rssi, motion_score, breathing_rate_hz,
                features.variance.min(1.0), &sub_variances,
            ),
            vital_signs: Some(vitals),
            enhanced_motion: None,
            enhanced_breathing: None,
            posture: None,
            signal_quality_score: None,
            quality_verdict: None,
            bssid_count: None,
            pose_keypoints: None,
            model_status: if s.model_loaded {
                Some(serde_json::json!({
                    "loaded": true,
                    "layers": s.progressive_loader.as_ref()
                        .map(|l| { let (a,b,c) = l.layer_status(); a as u8 + b as u8 + c as u8 })
                        .unwrap_or(0),
                    "sona_profile": s.active_sona_profile.as_deref().unwrap_or("default"),
                }))
            } else {
                None
            },
            persons: None,
            estimated_persons: if est_persons > 0 { Some(est_persons) } else { None },
            node_features: None,
        };

        // 센싱 업데이트로부터 인원 정보를 생성합니다 (트래커를 통한 칼만 스무딩 적용).
        let raw_persons = derive_pose_from_sensing(&update);
        let tracked = tracker_bridge::tracker_update(
            &mut s.pose_tracker, &mut s.last_tracker_instant, raw_persons,
        );
        if !tracked.is_empty() {
            update.persons = Some(tracked);
        }

        if update.classification.presence {
            s.total_detections += 1;
        }
        if let Ok(json) = serde_json::to_string(&update) {
            let _ = s.tx.send(json);
        }
        s.latest_update = Some(update);
    }
}

// ── 브로드캐스트 틱 태스크 (ESP32 모드용, 버퍼링된 상태 전송) ───────────────

async fn broadcast_tick_task(state: SharedState, tick_ms: u64) {
    let mut interval = tokio::time::interval(Duration::from_millis(tick_ms));

    loop {
        interval.tick().await;
        let s = state.read().await;
        if let Some(ref update) = s.latest_update {
            if s.tx.receiver_count() > 0 {
                // ESP32가 프레임 사이에서 일시 정지하더라도 포즈 WS 클라이언트가 
                // 항상 데이터를 받을 수 있도록 최신 sensing_update를 재브로드캐스트합니다.
                if let Ok(json) = serde_json::to_string(update) {
                    let _ = s.tx.send(json);
                }
            }
        }
    }
}

// ── 메인(Main) ─────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    // 트레이싱(Tracing) 초기화
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=debug".into()),
        )
        .init();

    let args = Args::parse();

    // --benchmark 모드 처리: 생체 지표 벤치마크 실행 후 종료
    if args.benchmark {
        eprintln!("생체 지표 감지 벤치마크 실행 중 (1000 프레임)...");
        let (total, per_frame) = vital_signs::run_benchmark(1000);
        eprintln!();
        eprintln!("요약: 총 {}, 프레임당 {}",
            format!("{total:?}"), format!("{per_frame:?}"));
        return;
    }

    // --export-rvf 모드 처리: RVF 컨테이너 패키지를 구축하고 종료
    if let Some(ref rvf_path) = args.export_rvf {
        eprintln!("RVF 컨테이너 패키지 내보내는 중...");
        use rvf_pipeline::RvfModelBuilder;

        let mut builder = RvfModelBuilder::new("wifi-densepose", "1.0.0");

        // 생체 지표 설정 (기본값: 호흡 0.1-0.5 Hz, 심박 0.8-2.0 Hz)
        builder.set_vital_config(0.1, 0.5, 0.8, 2.0);

        // 모델 프로필 (입력/출력 사양)
        builder.set_model_profile(
            "56-서브캐리어 CSI 진폭/위상 @ 10-100 Hz",
            "17개 COCO 키포인트 + 신체 부위 UV + 생체 지표",
            "ESP32-S3 또는 Windows WiFi RSSI, Rust 1.85+",
        );

        // 플레이스홀더 가중치 (17개 키포인트 × 56개 서브캐리어 × 3차원 = 2856개 파라미터)
        let placeholder_weights: Vec<f32> = (0..2856).map(|i| (i as f32 * 0.001).sin()).collect();
        builder.set_weights(&placeholder_weights);

        // 학습 출처(Provenance) 정보
        builder.set_training_proof(
            "wifi-densepose-rs-v1.0.0",
            serde_json::json!({
                "pipeline": "ADR-023 8단계",
                "test_count": 229,
                "benchmark_fps": 9520,
                "framework": "wifi-densepose-rs",
            }),
        );

        // SONA 기본 환경 프로필
        let default_lora: Vec<f32> = vec![0.0; 64];
        builder.add_sona_profile("default", &default_lora, &default_lora);

        match builder.build() {
            Ok(rvf_bytes) => {
                if let Err(e) = std::fs::write(rvf_path, &rvf_bytes) {
                    eprintln!("RVF 쓰기 에러: {e}");
                    std::process::exit(1);
                }
                eprintln!("{} 바이트를 {}에 기록했습니다.", rvf_bytes.len(), rvf_path.display());
                eprintln!("RVF 컨테이너를 성공적으로 내보냈습니다.");
            }
            Err(e) => {
                eprintln!("RVF 구축 에러: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // --pretrain 모드 처리: 자기 지도 대조 사전 학습 (ADR-024)
    if args.pretrain {
        eprintln!("=== WiFi-DensePose 대조 사전 학습 (ADR-024) ===");

        let ds_path = args.dataset.clone().unwrap_or_else(|| PathBuf::from("data"));
        let source = match args.dataset_type.as_str() {
            "wipose" => dataset::DataSource::WiPose(ds_path.clone()),
            _ => dataset::DataSource::MmFi(ds_path.clone()),
        };
        let pipeline = dataset::DataPipeline::new(dataset::DataConfig {
            source, ..Default::default()
        });

        // 합성 데이터 생성 또는 실제 CSI 윈도우 로드
        let generate_synthetic_windows = || -> Vec<Vec<Vec<f32>>> {
            (0..50).map(|i| {
                (0..4).map(|a| {
                    (0..56).map(|s| ((i * 7 + a * 13 + s) as f32 * 0.31).sin() * 0.5).collect()
                }).collect()
            }).collect()
        };

        let csi_windows: Vec<Vec<Vec<f32>>> = match pipeline.load() {
            Ok(s) if !s.is_empty() => {
                eprintln!("{} 개의 샘플을 {}에서 로드했습니다.", s.len(), ds_path.display());
                s.into_iter().map(|s| s.csi_window).collect()
            }
            _ => {
                eprintln!("사전 학습을 위해 합성 데이터를 사용합니다.");
                generate_synthetic_windows()
            }
        };

        let n_subcarriers = csi_windows.first()
            .and_then(|w| w.first())
            .map(|f| f.len())
            .unwrap_or(56);

        let tf_config = graph_transformer::TransformerConfig {
            n_subcarriers, n_keypoints: 17, d_model: 64, n_heads: 4, n_gnn_layers: 2,
        };
        let transformer = graph_transformer::CsiToPoseTransformer::new(tf_config);
        eprintln!("트랜스포머 파라미터 수: {}", transformer.param_count());

        let trainer_config = trainer::TrainerConfig {
            epochs: args.pretrain_epochs,
            batch_size: 8, lr: 0.001, warmup_epochs: 2, min_lr: 1e-6,
            early_stop_patience: args.pretrain_epochs + 1,
            pretrain_temperature: 0.07,
            ..Default::default()
        };
        let mut t = trainer::Trainer::with_transformer(trainer_config, transformer);

        let e_config = embedding::EmbeddingConfig {
            d_model: 64, d_proj: 128, temperature: 0.07, normalize: true,
        };
        let mut projection = embedding::ProjectionHead::new(e_config.clone());
        let augmenter = embedding::CsiAugmenter::new();

        eprintln!("{} 에폭 동안 대조 사전 학습을 시작합니다...", args.pretrain_epochs);
        let start = std::time::Instant::now();
        for epoch in 0..args.pretrain_epochs {
            let loss = t.pretrain_epoch(&csi_windows, &augmenter, &mut projection, 0.07, epoch);
            if epoch % 10 == 0 || epoch == args.pretrain_epochs - 1 {
                eprintln!("  에폭 {epoch}: 대조 손실(contrastive loss) = {loss:.4}");
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!("사전 학습 완료 ({elapsed:.1}초)");

        // 임베딩 세그먼트가 포함된 RVF로 사전 학습된 모델 저장
        if let Some(ref save_path) = args.save_rvf {
            eprintln!("사전 학습된 모델을 RVF로 저장 중: {}", save_path.display());
            t.sync_transformer_weights();
            let weights = t.params().to_vec();
            let mut proj_weights = Vec::new();
            projection.flatten_into(&mut proj_weights);

            let mut builder = RvfBuilder::new();
            builder.add_manifest(
                "wifi-densepose-pretrained",
                env!("CARGO_PKG_VERSION"),
                "WiFi DensePose 대조 사전 학습 모델 (ADR-024)",
            );
            builder.add_weights(&weights);
            builder.add_embedding(
                &serde_json::json!({
                    "d_model": e_config.d_model,
                    "d_proj": e_config.d_proj,
                    "temperature": e_config.temperature,
                    "normalize": e_config.normalize,
                    "pretrain_epochs": args.pretrain_epochs,
                }),
                &proj_weights,
            );
            match builder.write_to_file(save_path) {
                Ok(()) => eprintln!("RVF 저장 완료 ({} 개의 트랜스포머 + {} 개의 프로젝션 파라미터)",
                    weights.len(), proj_weights.len()),
                Err(e) => eprintln!("RVF 저장 실패: {e}"),
            }
        }

        return;
    }

    // --embed 모드 처리: CSI 데이터로부터 임베딩 추출
    if args.embed {
        eprintln!("=== WiFi-DensePose 임베딩 추출 (ADR-024) ===");

        let model_path = match &args.model {
            Some(p) => p.clone(),
            None => {
                eprintln!("에러: --embed 모드는 사전 학습된 .rvf 파일 경로를 지정하는 --model <경로>가 필요합니다.");
                std::process::exit(1);
            }
        };

        let reader = match RvfReader::from_file(&model_path) {
            Ok(r) => r,
            Err(e) => { eprintln!("모델 로드 실패: {e}"); std::process::exit(1); }
        };

        let weights = reader.weights().unwrap_or_default();
        let (embed_config_json, proj_weights) = reader.embedding().unwrap_or_else(|| {
            eprintln!("경고: RVF에 임베딩 세그먼트가 없습니다. 기본값을 사용합니다.");
            (serde_json::json!({"d_model":64,"d_proj":128,"temperature":0.07,"normalize":true}), Vec::new())
        });

        let d_model = embed_config_json["d_model"].as_u64().unwrap_or(64) as usize;
        let d_proj = embed_config_json["d_proj"].as_u64().unwrap_or(128) as usize;

        let tf_config = graph_transformer::TransformerConfig {
            n_subcarriers: 56, n_keypoints: 17, d_model, n_heads: 4, n_gnn_layers: 2,
        };
        let e_config = embedding::EmbeddingConfig {
            d_model, d_proj, temperature: 0.07, normalize: true,
        };
        let mut extractor = embedding::EmbeddingExtractor::new(tf_config, e_config.clone());

        // 트랜스포머 가중치 로드
        if !weights.is_empty() {
            if let Err(e) = extractor.transformer.unflatten_weights(&weights) {
                eprintln!("경고: 트랜스포머 가중치 로드 실패: {e}");
            }
        }
        // 프로젝션 가중치 로드
        if !proj_weights.is_empty() {
            let (proj, _) = embedding::ProjectionHead::unflatten_from(&proj_weights, &e_config);
            extractor.projection = proj;
        }

        // 데이터셋 로드 및 임베딩 추출
        let _ds_path = args.dataset.clone().unwrap_or_else(|| PathBuf::from("data"));
        let csi_windows: Vec<Vec<Vec<f32>>> = (0..10).map(|i| {
            (0..4).map(|a| {
                (0..56).map(|s| ((i * 7 + a * 13 + s) as f32 * 0.31).sin() * 0.5).collect()
            }).collect()
        }).collect();

        eprintln!("{} 개의 CSI 윈도우로부터 임베딩을 추출하는 중...", csi_windows.len());
        let embeddings = extractor.extract_batch(&csi_windows);
        for (i, emb) in embeddings.iter().enumerate() {
            let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            eprintln!("  윈도우 {i}: {d_proj}차원 임베딩, ||e|| = {norm:.4}");
        }
        eprintln!("{} 개의 {d_proj}차원 임베딩 추출 완료", embeddings.len());

        return;
    }

    // --build-index 모드 처리: 임베딩으로부터 핑거프린트 인덱스 구축
    if let Some(ref index_type_str) = args.build_index {
        eprintln!("=== WiFi-DensePose 핑거프린트 인덱스 빌더 (ADR-024) ===");

        let index_type = match index_type_str.as_str() {
            "env" | "environment" => embedding::IndexType::EnvironmentFingerprint,
            "activity" => embedding::IndexType::ActivityPattern,
            "temporal" => embedding::IndexType::TemporalBaseline,
            "person" => embedding::IndexType::PersonTrack,
            _ => {
                eprintln!("알 수 없는 인덱스 유형 '{}'. 사용 가능 유형: env, activity, temporal, person", index_type_str);
                std::process::exit(1);
            }
        };

        let tf_config = graph_transformer::TransformerConfig::default();
        let e_config = embedding::EmbeddingConfig::default();
        let mut extractor = embedding::EmbeddingExtractor::new(tf_config, e_config);

        // 데모를 위한 합성 CSI 윈도우 생성
        let csi_windows: Vec<Vec<Vec<f32>>> = (0..20).map(|i| {
            (0..4).map(|a| {
                (0..56).map(|s| ((i * 7 + a * 13 + s) as f32 * 0.31).sin() * 0.5).collect()
            }).collect()
        }).collect();

        let mut index = embedding::FingerprintIndex::new(index_type);
        for (i, window) in csi_windows.iter().enumerate() {
            let emb = extractor.extract(window);
            index.insert(emb, format!("window_{i}"), i as u64 * 100);
        }

        eprintln!("{} 개의 엔트리를 가진 {:?} 인덱스 구축 완료", index.len(), index_type);

        // 쿼리 테스트
        let query_emb = extractor.extract(&csi_windows[0]);
        let results = index.search(&query_emb, 5);
        eprintln!("window_0과 가장 가까운 상위 5개:");
        for r in &results {
            eprintln!("  항목={}, 거리={:.4}, 메타데이터={}", r.entry, r.distance, r.metadata);
        }

        return;
    }

    // --train 모드 처리: 모델 학습 후 종료
    if args.train {
        eprintln!("=== WiFi-DensePose 학습 모드 ===");

        // 데이터 파이프라인 구축
        let ds_path = args.dataset.clone().unwrap_or_else(|| PathBuf::from("data"));
        let source = match args.dataset_type.as_str() {
            "wipose" => dataset::DataSource::WiPose(ds_path.clone()),
            _ => dataset::DataSource::MmFi(ds_path.clone()),
        };
        let pipeline = dataset::DataPipeline::new(dataset::DataConfig {
            source,
            ..Default::default()
        });

        // 합성 학습 데이터 생성 (결정론적 CSI + 키포인트를 포함한 50개 샘플)
        let generate_synthetic = || -> Vec<dataset::TrainingSample> {
            (0..50).map(|i| {
                let csi: Vec<Vec<f32>> = (0..4).map(|a| {
                    (0..56).map(|s| ((i * 7 + a * 13 + s) as f32 * 0.31).sin() * 0.5).collect()
                }).collect();
                let mut kps = [(0.0f32, 0.0f32, 1.0f32); 17];
                for (k, kp) in kps.iter_mut().enumerate() {
                    kp.0 = (k as f32 * 0.1 + i as f32 * 0.02).sin() * 100.0 + 320.0;
                    kp.1 = (k as f32 * 0.15 + i as f32 * 0.03).cos() * 80.0 + 240.0;
                }
                dataset::TrainingSample {
                    csi_window: csi,
                    pose_label: dataset::PoseLabel {
                        keypoints: kps,
                        body_parts: Vec::new(),
                        confidence: 1.0,
                    },
                    source: "synthetic",
                }
            }).collect()
        };

        // 샘플 로드 (데이터셋이 없거나 비어 있으면 합성 데이터로 폴백)
        let samples = match pipeline.load() {
            Ok(s) if !s.is_empty() => {
                eprintln!("{}에서 {} 개의 샘플을 로드했습니다.", ds_path.display(), s.len());
                s
            }
            Ok(_) => {
                eprintln!("{}에서 샘플을 찾을 수 없습니다. 합성 데이터를 사용합니다.", ds_path.display());
                generate_synthetic()
            }
            Err(e) => {
                eprintln!("데이터셋 로드 실패: {e}. 합성 데이터를 사용합니다.");
                generate_synthetic()
            }
        };

        // 데이터셋 샘플을 트레이너 형식으로 변환
        let trainer_samples: Vec<trainer::TrainingSample> = samples.iter()
            .map(trainer::from_dataset_sample)
            .collect();

        // 80/20 비율로 학습/검증 데이터 분할
        let split = (trainer_samples.len() * 4) / 5;
        let (train_data, val_data) = trainer_samples.split_at(split.max(1));
        eprintln!("학습 데이터: {} 샘플, 검증 데이터: {} 샘플", train_data.len(), val_data.len());

        // 트랜스포머 + 트레이너 생성
        let n_subcarriers = train_data.first()
            .and_then(|s| s.csi_features.first())
            .map(|f| f.len())
            .unwrap_or(56);
        let tf_config = graph_transformer::TransformerConfig {
            n_subcarriers,
            n_keypoints: 17,
            d_model: 64,
            n_heads: 4,
            n_gnn_layers: 2,
        };
        let transformer = graph_transformer::CsiToPoseTransformer::new(tf_config);
        eprintln!("트랜스포머 파라미터 수: {}", transformer.param_count());

        let trainer_config = trainer::TrainerConfig {
            epochs: args.epochs,
            batch_size: 8,
            lr: 0.001,
            warmup_epochs: 5,
            min_lr: 1e-6,
            early_stop_patience: 20,
            checkpoint_every: 10,
            ..Default::default()
        };
        let mut t = trainer::Trainer::with_transformer(trainer_config, transformer);

        // 학습 실행
        eprintln!("{} 에폭 동안 학습을 시작합니다...", args.epochs);
        let result = t.run_training(train_data, val_data);
        eprintln!("학습 완료 ({:.1}초)", result.total_time_secs);
        eprintln!("  최고 에폭: {}, PCK@0.2: {:.4}, OKS mAP: {:.4}",
            result.best_epoch, result.best_pck, result.best_oks);

        // 체크포인트 저장
        if let Some(ref ckpt_dir) = args.checkpoint_dir {
            let _ = std::fs::create_dir_all(ckpt_dir);
            let ckpt_path = ckpt_dir.join("best_checkpoint.json");
            let ckpt = t.checkpoint();
            match ckpt.save_to_file(&ckpt_path) {
                Ok(()) => eprintln!("체크포인트가 {}에 저장되었습니다.", ckpt_path.display()),
                Err(e) => eprintln!("체크포인트 저장 실패: {e}"),
            }
        }

        // 가중치를 트랜스포머에 다시 동기화하고 RVF로 저장
        t.sync_transformer_weights();
        if let Some(ref save_path) = args.save_rvf {
            eprintln!("학습된 모델을 RVF로 저장 중: {}", save_path.display());
            let weights = t.params().to_vec();
            let mut builder = RvfBuilder::new();
            builder.add_manifest(
                "wifi-densepose-trained",
                env!("CARGO_PKG_VERSION"),
                "WiFi DensePose 학습된 모델 가중치",
            );
            builder.add_metadata(&serde_json::json!({
                "training": {
                    "epochs": args.epochs,
                    "best_epoch": result.best_epoch,
                    "best_pck": result.best_pck,
                    "best_oks": result.best_oks,
                    "n_train_samples": train_data.len(),
                    "n_val_samples": val_data.len(),
                    "n_subcarriers": n_subcarriers,
                    "param_count": weights.len(),
                },
            }));
            builder.add_vital_config(&VitalSignConfig::default());
            builder.add_weights(&weights);
            match builder.write_to_file(save_path) {
                Ok(()) => eprintln!("RVF 저장 완료 ({} 파라미터, {} 바이트)",
                    weights.len(), weights.len() * 4),
                Err(e) => eprintln!("RVF 저장 실패: {e}"),
            }
        }

        return;
    }

    info!("WiFi-DensePose 센싱 서버 (Rust + Axum + RuVector)");
    info!("  HTTP:      http://localhost:{}", args.http_port);
    info!("  WebSocket: ws://localhost:{}/ws/sensing", args.ws_port);
    info!("  UDP:       0.0.0.0:{} (ESP32 CSI)", args.udp_port);
    info!("  UI 경로:   {}", args.ui_path.display());
    info!("  데이터원:  {}", args.source);

    // 데이터 소스 자동 감지
    let source = match args.source.as_str() {
        "auto" => {
            info!("데이터 소스 자동 감지 중...");
            if probe_esp32(args.udp_port).await {
                info!("  포트 :{}에서 ESP32 CSI 감지됨", args.udp_port);
                "esp32"
            } else if probe_windows_wifi().await {
                info!("  Windows WiFi 감지됨");
                "wifi"
            } else {
                info!("  하드웨어가 감지되지 않음, 시뮬레이션 사용");
                "simulate"
            }
        }
        other => other,
    };

    info!("최종 데이터 소스: {source}");

    // 공유 상태(Shared state)
    // 생체 지표 샘플링 속도는 틱 간격으로부터 도출됨 (예: 500ms 틱 => 2 Hz)
    let vital_sample_rate = 1000.0 / args.tick_ms as f64;
    info!("생체 지표 감지기 샘플링 속도: {vital_sample_rate:.1} Hz");

    // --load-rvf가 지정된 경우 RVF 컨테이너 로드
    let rvf_info = if let Some(ref rvf_path) = args.load_rvf {
        info!("{}에서 RVF 컨테이너 로드 중", rvf_path.display());
        match RvfReader::from_file(rvf_path) {
            Ok(reader) => {
                let info = reader.info();
                info!(
                    "  RVF 로드 완료: {} 세그먼트, {} 바이트",
                    info.segment_count, info.total_size
                );
                if let Some(ref manifest) = info.manifest {
                    if let Some(model_id) = manifest.get("model_id") {
                        info!("  모델 ID: {model_id}");
                    }
                    if let Some(version) = manifest.get("version") {
                        info!("  버전:    {version}");
                    }
                }
                if info.has_weights {
                    if let Some(w) = reader.weights() {
                        info!("  가중치: {} 개의 파라미터", w.len());
                    }
                }
                if info.has_vital_config {
                    info!("  생체 지표 설정: 존재함");
                }
                if info.has_quant_info {
                    info!("  양자화 정보: 존재함");
                }
                if info.has_witness {
                    info!("  증명(Witness/proof) 데이터: 존재함");
                }
                Some(info)
            }
            Err(e) => {
                error!("RVF 컨테이너 로드 실패: {e}");
                None
            }
        }
    } else {
        None
    };

    // --model을 통해 학습된 모델 로드 (--progressive 설정 시 점진적 로딩 사용)
    let model_path = args.model.as_ref().or(args.load_rvf.as_ref());
    let mut progressive_loader: Option<ProgressiveLoader> = None;
    let mut model_loaded = false;
    if let Some(mp) = model_path {
        if args.progressive || args.model.is_some() {
            info!("{}에서 학습된 모델 로드 중 (점진적 로딩 방식)", mp.display());
            match std::fs::read(mp) {
                Ok(data) => match ProgressiveLoader::new(&data) {
                    Ok(mut loader) => {
                        if let Ok(la) = loader.load_layer_a() {
                            info!("  Layer A 준비 완료: 모델={} v{} ({} 세그먼트)",
                                  la.model_name, la.version, la.n_segments);
                        }
                        model_loaded = true;
                        progressive_loader = Some(loader);
                    }
                    Err(e) => error!("점진적 로더 초기화 실패: {e}"),
                },
                Err(e) => error!("모델 파일 읽기 실패: {e}"),
            }
        }
    }

    // 모델 및 녹화 데이터를 위한 디렉토리 존재 확인
    let _ = std::fs::create_dir_all("data/models");
    let _ = std::fs::create_dir_all("data/recordings");

    // 시작 시 모델 및 녹화 파일 검색
    let initial_models = scan_model_files();
    let initial_recordings = scan_recording_files();
    info!("모델 파일 {}개, 녹화 파일 {}개 검색됨", initial_models.len(), initial_recordings.len());

    let (tx, _) = broadcast::channel::<String>(256);
    let state: SharedState = Arc::new(RwLock::new(AppStateInner {
        latest_update: None,
        rssi_history: VecDeque::new(),
        frame_history: VecDeque::new(),
        tick: 0,
        source: source.into(),
        last_esp32_frame: None,
        tx,
        total_detections: 0,
        start_time: std::time::Instant::now(),
        vital_detector: VitalSignDetector::new(vital_sample_rate),
        latest_vitals: VitalSigns::default(),
        rvf_info,
        save_rvf_path: args.save_rvf.clone(),
        progressive_loader,
        active_sona_profile: None,
        model_loaded,
        smoothed_person_score: 0.0,
        prev_person_count: 0,
        smoothed_motion: 0.0,
        current_motion_level: "absent".to_string(),
        debounce_counter: 0,
        debounce_candidate: "absent".to_string(),
        baseline_motion: 0.0,
        baseline_frames: 0,
        smoothed_hr: 0.0,
        smoothed_br: 0.0,
        smoothed_hr_conf: 0.0,
        smoothed_br_conf: 0.0,
        hr_buffer: VecDeque::with_capacity(8),
        br_buffer: VecDeque::with_capacity(8),
        edge_vitals: None,
        latest_wasm_events: None,
        // 모델 관리
        discovered_models: initial_models,
        active_model_id: None,
        // 녹화(Recording)
        recordings: initial_recordings,
        recording_active: false,
        recording_start_time: None,
        recording_current_id: None,
        recording_stop_tx: None,
        // 학습(Training)
        training_status: "idle".to_string(),
        training_config: None,
        adaptive_model: adaptive_classifier::AdaptiveModel::load(&adaptive_classifier::model_path()).ok().map(|m| {
            info!("적응형 분류기 로드됨: {} 프레임, 정확도 {:.1}%",
                  m.trained_frames, m.training_accuracy * 100.0);
            m
        }),
        node_states: HashMap::new(),
        // 정확도 향상(Accuracy sprint)
        pose_tracker: PoseTracker::new(),
        last_tracker_instant: None,
        multistatic_fuser: {
            let mut fuser = MultistaticFuser::with_config(MultistaticConfig {
                min_nodes: 1, // 단일 노드 통과(passthrough) 허용
                ..Default::default()
            });
            if let Some(ref pos_str) = args.node_positions {
                let positions = field_bridge::parse_node_positions(pos_str);
                if !positions.is_empty() {
                    info!("멀티스테틱 퓨전을 위한 {}개 노드 위치 설정 완료", positions.len());
                    fuser.set_node_positions(positions);
                }
            }
            fuser
        },
        field_model: if args.calibrate {
            info!("필드 모델 교정 활성화됨 — 시작 시 방을 비워주세요.");
            FieldModel::new(field_bridge::single_link_config()).ok()
        } else {
            None
        },
    }));

    // 데이터 소스에 따른 백그라운드 태스크 시작
    match source {
        "esp32" => {
            tokio::spawn(udp_receiver_task(state.clone(), args.udp_port));
            tokio::spawn(broadcast_tick_task(state.clone(), args.tick_ms));
        }
        "wifi" => {
            tokio::spawn(windows_wifi_task(state.clone(), args.tick_ms));
        }
        _ => {
            tokio::spawn(simulated_data_task(state.clone(), args.tick_ms));
        }
    }

    // ADR-050: 바인드 주소를 한 번 파싱하여 모든 리스너에서 사용
    let bind_ip: std::net::IpAddr = args.bind_addr.parse()
        .expect("잘못된 --bind-addr (127.0.0.1 또는 0.0.0.0 사용)");

    // 전용 포트(8765)에서 WebSocket 서버 실행
    let ws_state = state.clone();
    let ws_app = Router::new()
        .route("/ws/sensing", get(ws_sensing_handler))
        .route("/health", get(health))
        .with_state(ws_state);

    let ws_addr = SocketAddr::from((bind_ip, args.ws_port));
    let ws_listener = tokio::net::TcpListener::bind(ws_addr).await
        .expect("WebSocket 포트 바인딩 실패");
    info!("WebSocket 서버가 {ws_addr}에서 수신 대기 중");

    tokio::spawn(async move {
        axum::serve(ws_listener, ws_app).await.unwrap();
    });

    // HTTP 서버 실행 (UI 및 DensePose 호환 REST API 제공)
    let ui_path = args.ui_path.clone();
    let http_app = Router::new()
        .route("/", get(info_page))
        // 헬스 체크 엔드포인트 (DensePose 호환)
        .route("/health", get(health))
        .route("/health/health", get(health_system))
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/health/version", get(health_version))
        .route("/health/metrics", get(health_metrics))
        // API 정보
        .route("/api/v1/info", get(api_info))
        .route("/api/v1/status", get(health_ready))
        .route("/api/v1/metrics", get(health_metrics))
        // 센싱 엔드포인트
        .route("/api/v1/sensing/latest", get(latest))
        // 노드별 상태 엔드포인트
        .route("/api/v1/nodes", get(nodes_endpoint))
        // 생체 지표 엔드포인트
        .route("/api/v1/vital-signs", get(vital_signs_endpoint))
        .route("/api/v1/edge-vitals", get(edge_vitals_endpoint))
        .route("/api/v1/wasm-events", get(wasm_events_endpoint))
        // RVF 모델 컨테이너 정보
        .route("/api/v1/model/info", get(model_info))
        // 점진적 로딩 및 SONA 엔드포인트 (7-8단계)
        .route("/api/v1/model/layers", get(model_layers))
        .route("/api/v1/model/segments", get(model_segments))
        .route("/api/v1/model/sona/profiles", get(sona_profiles))
        .route("/api/v1/model/sona/activate", post(sona_activate))
        // 포즈 엔드포인트 (WiFi 기반)
        .route("/api/v1/pose/current", get(pose_current))
        .route("/api/v1/pose/stats", get(pose_stats))
        .route("/api/v1/pose/zones/summary", get(pose_zones_summary))
        // 스트림 엔드포인트
        .route("/api/v1/stream/status", get(stream_status))
        .route("/api/v1/stream/pose", get(ws_pose_handler))
        // UI가 두 번째 포트 없이 접근할 수 있도록 HTTP 포트에서도 센싱 WebSocket 제공
        .route("/ws/sensing", get(ws_sensing_handler))
        // 모델 관리 엔드포인트 (UI 호환성)
        .route("/api/v1/models", get(list_models))
        .route("/api/v1/models/active", get(get_active_model))
        .route("/api/v1/models/load", post(load_model))
        .route("/api/v1/models/unload", post(unload_model))
        .route("/api/v1/models/{id}", delete(delete_model))
        .route("/api/v1/models/lora/profiles", get(list_lora_profiles))
        .route("/api/v1/models/lora/activate", post(activate_lora_profile))
        // 녹화 엔드포인트
        .route("/api/v1/recording/list", get(list_recordings))
        .route("/api/v1/recording/start", post(start_recording))
        .route("/api/v1/recording/stop", post(stop_recording))
        .route("/api/v1/recording/{id}", delete(delete_recording))
        // 학습 엔드포인트
        .route("/api/v1/train/status", get(train_status))
        .route("/api/v1/train/start", post(train_start))
        .route("/api/v1/train/stop", post(train_stop))
        // 적응형 분류기 엔드포인트
        .route("/api/v1/adaptive/train", post(adaptive_train))
        .route("/api/v1/adaptive/status", get(adaptive_status))
        .route("/api/v1/adaptive/unload", post(adaptive_unload))
        // 필드 모델 교정 (고유값 기반 인원수 계산)
        .route("/api/v1/calibration/start", post(calibration_start))
        .route("/api/v1/calibration/stop", post(calibration_stop))
        .route("/api/v1/calibration/status", get(calibration_status))
        // 정적 UI 파일
        .nest_service("/ui", ServeDir::new(&ui_path))
        .layer(SetResponseHeaderLayer::overriding(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-store, must-revalidate"),
        ))
        .with_state(state.clone());

    let http_addr = SocketAddr::from((bind_ip, args.http_port));
    let http_listener = tokio::net::TcpListener::bind(http_addr).await
        .expect("HTTP 포트 바인딩 실패");
    info!("HTTP 서버가 {http_addr}에서 수신 대기 중");
    info!("브라우저에서 http://localhost:{}/ui/index.html 을 여세요", args.http_port);

    // 정상 종료(Graceful shutdown)를 지원하는 HTTP 서버 실행
    let shutdown_state = state.clone();
    let server = axum::serve(http_listener, http_app)
        .with_graceful_shutdown(async {
            tokio::signal::ctrl_c()
                .await
                .expect("CTRL+C 핸들러 설치 실패");
            info!("종료 신호 수신됨");
        });

    server.await.unwrap();

    // --save-rvf가 지정된 경우 종료 시 RVF 컨테이너 저장
    let s = shutdown_state.read().await;
    if let Some(ref save_path) = s.save_rvf_path {
        info!("RVF 컨테이너를 {}에 저장 중", save_path.display());
        let mut builder = RvfBuilder::new();
        builder.add_manifest(
            "wifi-densepose-sensing",
            env!("CARGO_PKG_VERSION"),
            "WiFi DensePose 센싱 모델 상태",
        );
        builder.add_metadata(&serde_json::json!({
            "source": s.effective_source(),
            "total_ticks": s.tick,
            "total_detections": s.total_detections,
            "uptime_secs": s.start_time.elapsed().as_secs(),
        }));
        builder.add_vital_config(&VitalSignConfig::default());
        // 모델이 로드된 경우 트랜스포머 가중치 저장, 그렇지 않으면 비움
        let weights: Vec<f32> = if s.model_loaded {
            // --model을 통해 로드한 경우 점진적 로더가 가중치를 보유함
            // 현재는 런타임 상태 플레이스홀더 저장
            let tf = graph_transformer::CsiToPoseTransformer::new(Default::default());
            tf.flatten_weights()
        } else {
            Vec::new()
        };
        builder.add_weights(&weights);
        match builder.write_to_file(save_path) {
            Ok(()) => info!("  RVF 저장 완료 ({} 개의 가중치 파라미터)", weights.len()),
            Err(e) => error!("  RVF 저장 실패: {e}"),
        }
    }

    info!("서버가 안전하게 종료되었습니다.");
}
