//! RuvSense -- 멀티스테틱 WiFi DensePose를 위한 센싱 우선 RF 모드 (ADR-029)
//!
//! 이 바운디드 컨텍스트(bounded context)는 여러 WiFi 채널에 걸쳐 있는 여러 ESP32 노드의 
//! CSI를 융합하여, 매 50ms TDMA 주기마다 하나의 일관된 센싱 프레임을 생성하는 
//! 멀티스테틱 센싱 파이프라인을 구현합니다 (20 Hz 출력).
//!
//! # 아키텍처
//!
//! 파이프라인은 다음 6단계를 거쳐 흐릅니다:
//!
//! 1. **멀티밴드 융합 (Multi-Band Fusion)** (`multiband`) -- 채널 호핑으로부터 얻은 
//!    채널별 CSI 프레임들을 노드당 하나의 광대역 가상 스냅샷으로 집계.
//! 2. **위상 정렬 (Phase Alignment)** (`phase_align`) -- `ruvector-solver::NeumannSolver`를 
//!    사용하여 채널 간 LO 유발 위상 회전을 보정.
//! 3. **멀티스테틱 퓨전 (Multistatic Fusion)** (`multistatic`) -- `ruvector-attn-mincut`을 
//!    통한 어텐션 기반 노드 간 가중치 부여로 N개 노드의 관측치를 하나의 `FusedSensingFrame`으로 융합.
//! 4. **가간섭성 점수 산정 (Coherence Scoring)** (`coherence`) -- 실행 중인 참조 템플릿에 대해 
//!    서브캐리어별 z-score 가간섭성을 계산.
//! 5. **가간섭성 게이팅 (Coherence Gating)** (`coherence_gate`) -- 임계값 기반 게이트 결정 
//!    적용: Accept / PredictOnly / Reject / Recalibrate.
//! 6. **포즈 트래킹 (Pose Tracking)** (`pose_tracker`) -- 수명 주기 상태 머신 및 
//!    AETHER re-ID 임베딩을 지원하는 17-키포인트 칼만 트래커.
//!
//! # RuVector 크레이트 사용 현황
//!
//! - `ruvector-solver` -- 위상 정렬, 가간섭성 분해
//! - `ruvector-attn-mincut` -- 노드 간 스펙트로그램 퓨전
//! - `ruvector-mincut` -- 인원 분리 및 트랙 할당
//! - `ruvector-attention` -- 채널 간 특징 가중치 부여
//!
//! # 참고 문헌
//!
//! - ADR-029: Project RuvSense
//! - IEEE 802.11bf-2024 WLAN Sensing

// ADR-030: 고급 센싱 단계 (Exotic sensing tiers)
pub mod adversarial;
pub mod cross_room;
pub mod field_model;
pub mod gesture;
pub mod intention;
pub mod longitudinal;
pub mod tomography;

// ADR-032a: Midstreamer 기반 향상된 센싱
pub mod temporal_gesture;
pub mod attractor_drift;

// ADR-029: 핵심 멀티스테틱 파이프라인
pub mod coherence;
pub mod coherence_gate;
pub mod multiband;
pub mod multistatic;
pub mod phase_align;
pub mod pose_tracker;

// 편리한 접근을 위해 핵심 타입들을 다시 내보내기(Re-export) 함
pub use coherence::CoherenceState;
pub use coherence_gate::{GateDecision, GatePolicy};
pub use multiband::MultiBandCsiFrame;
pub use multistatic::FusedSensingFrame;
pub use phase_align::{PhaseAligner, PhaseAlignError};
pub use pose_tracker::{
    CompressedPoseHistory, KeypointState, PoseTrack, SkeletonConstraints,
    TemporalKeypointAttention, TrackLifecycleState,
};

/// 전신 포즈 스켈레톤의 키포인트 수 (COCO-17 기준).
pub const NUM_KEYPOINTS: usize = 17;

/// COCO-17 컨벤션을 따르는 키포인트 인덱스.
pub mod keypoint {
    pub const NOSE: usize = 0;
    pub const LEFT_EYE: usize = 1;
    pub const RIGHT_EYE: usize = 2;
    pub const LEFT_EAR: usize = 3;
    pub const RIGHT_EAR: usize = 4;
    pub const LEFT_SHOULDER: usize = 5;
    pub const RIGHT_SHOULDER: usize = 6;
    pub const LEFT_ELBOW: usize = 7;
    pub const RIGHT_ELBOW: usize = 8;
    pub const LEFT_WRIST: usize = 9;
    pub const RIGHT_WRIST: usize = 10;
    pub const LEFT_HIP: usize = 11;
    pub const RIGHT_HIP: usize = 12;
    pub const LEFT_KNEE: usize = 13;
    pub const RIGHT_KNEE: usize = 14;
    pub const LEFT_ANKLE: usize = 15;
    pub const RIGHT_ANKLE: usize = 16;

    /// 토르소(몸통) 키포인트 인덱스 (양 어깨, 양 엉덩이).
    pub const TORSO_INDICES: &[usize] = &[
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_HIP,
        RIGHT_HIP,
    ];
}

/// 포즈 트랙의 고유 식별자.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrackId(pub u64);

impl TrackId {
    /// 새로운 트랙 식별자를 생성합니다.
    pub fn new(id: u64) -> Self {
        Self(id)
    }
}

impl std::fmt::Display for TrackId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Track({})", self.0)
    }
}

/// RuvSense 파이프라인 전반에서 공유되는 에러 타입.
#[derive(Debug, thiserror::Error)]
pub enum RuvSenseError {
    /// 위상 정렬 실패.
    #[error("위상 정렬 에러: {0}")]
    PhaseAlign(#[from] phase_align::PhaseAlignError),

    /// 멀티밴드 융합 에러.
    #[error("멀티밴드 융합 에러: {0}")]
    MultiBand(#[from] multiband::MultiBandError),

    /// 멀티스테틱 퓨전 에러.
    #[error("멀티스테틱 퓨전 에러: {0}")]
    Multistatic(#[from] multistatic::MultistaticError),

    /// 가간섭성 계산 에러.
    #[error("가간섭성 계산 에러: {0}")]
    Coherence(#[from] coherence::CoherenceError),

    /// 포즈 트래커 에러.
    #[error("포즈 트래커 에러: {0}")]
    PoseTracker(#[from] pose_tracker::PoseTrackerError),
}

/// RuvSense 연산을 위한 공통 결과(Result) 타입.
pub type Result<T> = std::result::Result<T, RuvSenseError>;

/// RuvSense 파이프라인 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct RuvSenseConfig {
    /// 멀티스테틱 메시 내의 최대 노드 수.
    pub max_nodes: usize,
    /// 타겟 출력 속도 (Hz).
    pub target_hz: f64,
    /// 호핑 시퀀스 내의 채널 수.
    pub num_channels: usize,
    /// 가간섭성 수락 임계값 (기본값 0.85).
    pub coherence_accept: f32,
    /// 가간섭성 드리프트 임계값 (기본값 0.5).
    pub coherence_drift: f32,
    /// 재캘리브레이션 전 최대 신선도 상실 프레임 수 (기본값 200 = 20Hz 기준 10초).
    pub max_stale_frames: u64,
    /// AETHER re-ID를 위한 임베딩 차원 (기본값 128).
    pub embedding_dim: usize,
}

impl Default for RuvSenseConfig {
    fn default() -> Self {
        Self {
            max_nodes: 4,
            target_hz: 20.0,
            num_channels: 3,
            coherence_accept: 0.85,
            coherence_drift: 0.5,
            max_stale_frames: 200,
            embedding_dim: 128,
        }
    }
}

/// RuvSense 멀티스테틱 센싱을 위한 최상위 파이프라인 오케스트레이터.
///
/// 노드별 원시 CSI 프레임으로부터 멀티밴드 융합, 위상 정렬, 멀티스테틱 퓨전, 
/// 가간섭성 게이팅을 거쳐 최종적으로 포즈 트래커에 이르는 흐름을 조율합니다.
pub struct RuvSensePipeline {
    config: RuvSenseConfig,
    phase_aligner: PhaseAligner,
    coherence_state: CoherenceState,
    gate_policy: GatePolicy,
    frame_counter: u64,
}

impl RuvSensePipeline {
    /// 기본 설정을 사용하여 새로운 파이프라인을 생성합니다.
    pub fn new() -> Self {
        Self::with_config(RuvSenseConfig::default())
    }

    /// 주어진 설정을 사용하여 새로운 파이프라인을 생성합니다.
    pub fn with_config(config: RuvSenseConfig) -> Self {
        let n_sub = 56; // 표준(canonical) 서브캐리어 수
        Self {
            phase_aligner: PhaseAligner::new(config.num_channels),
            coherence_state: CoherenceState::new(n_sub, config.coherence_accept),
            gate_policy: GatePolicy::new(
                config.coherence_accept,
                config.coherence_drift,
                config.max_stale_frames,
            ),
            config,
            frame_counter: 0,
        }
    }

    /// 현재 파이프라인 설정에 대한 참조를 반환합니다.
    pub fn config(&self) -> &RuvSenseConfig {
        &self.config
    }

    /// 처리된 총 프레임 수를 반환합니다.
    pub fn frame_count(&self) -> u64 {
        self.frame_counter
    }

    /// 현재 가간섭성 상태에 대한 참조를 반환합니다.
    pub fn coherence_state(&self) -> &CoherenceState {
        &self.coherence_state
    }

    /// 프레임 카운터를 증가시킵니다 (매 센싱 주기마다 호출됨).
    pub fn tick(&mut self) {
        self.frame_counter += 1;
    }
}

impl Default for RuvSensePipeline {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn default_config_values() {
        let cfg = RuvSenseConfig::default();
        assert_eq!(cfg.max_nodes, 4);
        assert!((cfg.target_hz - 20.0).abs() < f64::EPSILON);
        assert_eq!(cfg.num_channels, 3);
        assert!((cfg.coherence_accept - 0.85).abs() < f32::EPSILON);
        assert!((cfg.coherence_drift - 0.5).abs() < f32::EPSILON);
        assert_eq!(cfg.max_stale_frames, 200);
        assert_eq!(cfg.embedding_dim, 128);
    }
...
    #[test]
    fn track_id_display() {
        let tid = TrackId::new(42);
        assert_eq!(format!("{}", tid), "Track(42)");
        assert_eq!(tid.0, 42);
    }

    #[test]
    fn keypoint_constants() {
        assert_eq!(keypoint::NOSE, 0);
        assert_eq!(keypoint::LEFT_ANKLE, 15);
        assert_eq!(keypoint::RIGHT_ANKLE, 16);
        assert_eq!(keypoint::TORSO_INDICES.len(), 4);
    }

    #[test]
    fn num_keypoints_is_17() {
        assert_eq!(NUM_KEYPOINTS, 17);
    }
...
    #[test]
    fn error_display() {
        let err = RuvSenseError::Coherence(coherence::CoherenceError::EmptyInput);
        let msg = format!("{}", err);
        assert!(msg.contains("Coherence"));
    }

    #[test]
    fn pipeline_coherence_state_accessible() {
        let pipe = RuvSensePipeline::new();
        let cs = pipe.coherence_state();
        assert!(cs.score() >= 0.0);
    }
}
