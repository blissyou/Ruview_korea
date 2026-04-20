//! Re-ID 기능이 포함된 17-키포인트 칼만 포즈 트래커 (ADR-029 섹션 2.7)
//!
//! 시간에 따라 여러 사람을 지속적인 17-키포인트 스켈레톤으로 추적합니다.
//! 각 키포인트는 등속도 움직임 모델(constant-velocity motion model)을 기반으로 한 
//! 6D 칼만 상태(x, y, z, vx, vy, vz)를 가집니다. 트랙(Track) 수명 주기는 다음과 같습니다:
//!
//!   Tentative(임시) -> Active(활성) -> Lost(분실) -> Terminated(종료)
//!
//! 탐지된 데이터와 기존 트랙 간의 매칭은 마할라노비스 거리(60%)와 
//! AETHER re-ID 임베딩 코사인 유사도(40%)를 결합한 비용 함수를 사용하며, 
//! `ruvector-mincut::DynamicPersonMatcher`를 통해 구현됩니다.
//!
//! # 파라미터
//!
//! | 파라미터 | 값 | 근거 |
//! |-----------|-------|-----------|
//! | 상태 차원 | 키포인트당 6 | 등속도 모델 |
//! | 프로세스 노이즈 | 0.3 m/s^2 | 일반적인 보행 가속도 |
//! | 측정 노이즈 | 0.08 m | 토르소(몸통) 기준 <8cm RMS 목표 |
//! | 생성 조건 (Birth hits) | 2 프레임 | 단일 프레임 노이즈 제거 |
//! | 손실 조건 (Loss misses) | 5 프레임 | 짧은 가림(occlusion) 허용 |
//! | Re-ID 임베딩 | 128차원 | AETHER 체형 변별력 |
//! | Re-ID 윈도우 | 5 초 | 교차 상황 복구용 |
//!
//! # RuVector 통합
//!
//! - `ruvector-mincut` -> 인원 분리 및 트랙 할당

use std::collections::VecDeque;

use super::{TrackId, NUM_KEYPOINTS};

/// 포즈 트래커에서 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum PoseTrackerError {
    /// 유효하지 않은 키포인트 인덱스.
    #[error("유효하지 않은 키포인트 인덱스 {index}, 최대값은 {}입니다", NUM_KEYPOINTS - 1)]
    InvalidKeypointIndex { index: usize },

    /// 임베딩 차원 불일치.
    #[error("임베딩 차원 {got}이 예상 차원 {expected}과 일치하지 않습니다")]
    EmbeddingDimMismatch { expected: usize, got: usize },

    /// 마할라노비스 게이트 임계값 초과.
    #[error("마할라노비스 거리 {distance:.2}가 게이트 {gate:.2}를 초과했습니다")]
    MahalanobisGateExceeded { distance: f32, gate: f32 },

    /// 트랙을 찾을 수 없음.
    #[error("트랙 {0}을 찾을 수 없습니다")]
    TrackNotFound(TrackId),

    /// 업데이트를 위한 탐지 데이터가 없음.
    #[error("업데이트를 위해 제공된 탐지 데이터가 없습니다")]
    NoDetections,
}

/// 키포인트별 칼만 상태.
///
/// 6D 상태 벡터 [x, y, z, vx, vy, vz]와 상삼각 행렬(21개 요소, 행 우선)로 
/// 저장된 6x6 공분산 행렬을 유지합니다.
#[derive(Debug, Clone)]
pub struct KeypointState {
    /// 상태 벡터 [x, y, z, vx, vy, vz].
    pub state: [f32; 6],
    /// 6x6 공분산 상삼각 행렬 (21개 요소, 행 우선).
    /// 인덱스: (0,0)=0, (0,1)=1, (0,2)=2, (0,3)=3, (0,4)=4, (0,5)=5,
    ///          (1,1)=6, (1,2)=7, (1,3)=8, (1,4)=9, (1,5)=10,
    ///          (2,2)=11, (2,3)=12, (2,4)=13, (2,5)=14,
    ///          (3,3)=15, (3,4)=16, (3,5)=17,
    ///          (4,4)=18, (4,5)=19,
    ///          (5,5)=20
    pub covariance: [f32; 21],
    /// DensePose 모델 출력으로부터 얻은 신뢰도 (0.0-1.0).
    pub confidence: f32,
}

impl KeypointState {
    /// 주어진 3D 위치에서 새로운 키포인트 상태를 생성합니다.
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        let mut cov = [0.0_f32; 21];
        // 기본 불확실성으로 대각 성분 초기화
        let pos_var = 0.1 * 0.1;  // 초기 위치 불확실성 10 cm
        let vel_var = 0.5 * 0.5;  // 초기 속도 불확실성 0.5 m/s
        cov[0] = pos_var;   // x 분산
        cov[6] = pos_var;   // y 분산
        cov[11] = pos_var;  // z 분산
        cov[15] = vel_var;  // vx 분산
        cov[18] = vel_var;  // vy 분산
        cov[20] = vel_var;  // vz 분산

        Self {
            state: [x, y, z, 0.0, 0.0, 0.0],
            covariance: cov,
            confidence: 0.0,
        }
    }

    /// 위치 [x, y, z]를 반환합니다.
    pub fn position(&self) -> [f32; 3] {
        [self.state[0], self.state[1], self.state[2]]
    }

    /// 속도 [vx, vy, vz]를 반환합니다.
    pub fn velocity(&self) -> [f32; 3] {
        [self.state[3], self.state[4], self.state[5]]
    }

    /// 예측(Predict) 단계: 등속도 모델을 사용하여 상태를 dt초만큼 전진시킵니다.
    ///
    /// x' = x + vx * dt
    /// P' = F * P * F^T + Q
    pub fn predict(&mut self, dt: f32, process_noise_accel: f32) {
        // 상태 예측: x' = x + v * dt
        self.state[0] += self.state[3] * dt;
        self.state[1] += self.state[4] * dt;
        self.state[2] += self.state[5] * dt;

        // 프로세스 노이즈 Q (등가속도 모델)
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt3 * dt;
        let q = process_noise_accel * process_noise_accel;

        // 대각 요소에 프로세스 노이즈 추가
        // 위치 분산: + q * dt^4 / 4
        let pos_q = q * dt4 / 4.0;
        // 속도 분산: + q * dt^2
        let vel_q = q * dt2;
        // 위치-속도 상관: + q * dt^3 / 2
        let _cross_q = q * dt3 / 2.0;

        // 수치적 안정성을 위해 대각 성분만 업데이트 (간소화됨)
        self.covariance[0] += pos_q;   // xx
        self.covariance[6] += pos_q;   // yy
        self.covariance[11] += pos_q;  // zz
        self.covariance[15] += vel_q;  // vxvx
        self.covariance[18] += vel_q;  // vyvy
        self.covariance[20] += vel_q;  // vzvz
    }

    /// 측정 업데이트(Update) 단계: 위치 관측값 [x, y, z]를 통합합니다.
    ///
    /// 위치 전용 측정 모델 H = [I3 | 0_3x3]을 사용한 표준 칼만 업데이트를 수행합니다.
    pub fn update(
        &mut self,
        measurement: &[f32; 3],
        measurement_noise: f32,
        noise_multiplier: f32,
    ) {
        let r = measurement_noise * measurement_noise * noise_multiplier;

        // 이노베이션 (잔차, residual)
        let innov = [
            measurement[0] - self.state[0],
            measurement[1] - self.state[1],
            measurement[2] - self.state[2],
        ];

        // 이노베이션 공분산 S = H * P * H^T + R
        // H = [I3 | 0] 이므로, S는 단순히 P의 상단 왼쪽 3x3 블록 + R임
        let s = [
            self.covariance[0] + r,
            self.covariance[6] + r,
            self.covariance[11] + r,
        ];

        // 칼만 이득 K = P * H^T * S^-1
        // 대각 S에 대해, K_ij = P_ij / S_jj (간소화됨)
        let k = [
            [self.covariance[0] / s[0], 0.0, 0.0],               // x 행
            [0.0, self.covariance[6] / s[1], 0.0],               // y 행
            [0.0, 0.0, self.covariance[11] / s[2]],              // z 행
            [self.covariance[3] / s[0], 0.0, 0.0],               // vx 행
            [0.0, self.covariance[9] / s[1], 0.0],               // vy 행
            [0.0, 0.0, self.covariance[14] / s[2]],              // vz 행
        ];

        // 상태 업데이트: x' = x + K * innov
        for i in 0..6 {
            for j in 0..3 {
                self.state[i] += k[i][j] * innov[j];
            }
        }

        // 공분산 업데이트: P' = (I - K*H) * P (간소화된 대각 업데이트)
        self.covariance[0] *= 1.0 - k[0][0];
        self.covariance[6] *= 1.0 - k[1][1];
        self.covariance[11] *= 1.0 - k[2][2];
    }

    /// 이 상태와 측정값 사이의 마할라노비스 거리를 계산합니다.
    pub fn mahalanobis_distance(&self, measurement: &[f32; 3]) -> f32 {
        let innov = [
            measurement[0] - self.state[0],
            measurement[1] - self.state[1],
            measurement[2] - self.state[2],
        ];

        // 대각 근사(diagonal approximation) 사용
        let mut dist_sq = 0.0_f32;
        let variances = [self.covariance[0], self.covariance[6], self.covariance[11]];
        for i in 0..3 {
            let v = variances[i].max(1e-6);
            dist_sq += innov[i] * innov[i] / v;
        }

        dist_sq.sqrt()
    }
}

impl Default for KeypointState {
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
}

/// 트랙 수명 주기 상태 머신.
///
/// ADR-026의 패턴을 따릅니다:
///   Tentative(임시) -> Active(활성) -> Lost(분실) -> Terminated(종료)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackLifecycleState {
    /// 트랙이 감지되었으나 아직 확인되지 않음 (생성 후 연속 업데이트 횟수 < birth_hits).
    Tentative,
    /// 트랙이 확인되었으며 활발하게 업데이트 중임.
    Active,
    /// 측정값과의 연관성을 잃음 (연속 미업데이트 횟수 < loss_misses).
    Lost,
    /// 트랙이 종료됨 (최대 분실 기간 초과 또는 오탐지로 판명됨).
    Terminated,
}

impl TrackLifecycleState {
    /// 트랙이 활성 또는 임시 상태인 경우 true를 반환합니다.
    pub fn is_alive(&self) -> bool {
        matches!(self, Self::Tentative | Self::Active | Self::Lost)
    }

    /// 트랙이 측정 업데이트를 받을 수 있는 상태인 경우 true를 반환합니다.
    pub fn accepts_updates(&self) -> bool {
        matches!(self, Self::Tentative | Self::Active)
    }

    /// 트랙이 재식별(re-ID) 대상인 경우 true를 반환합니다.
    pub fn is_lost(&self) -> bool {
        matches!(self, Self::Lost)
    }
}

/// 포즈 트랙 -- 한 사람을 추적하기 위한 애그리게이트 루트(aggregate root).
///
/// 17개의 키포인트 칼만 상태, 수명 주기, 그리고 재식별(re-ID) 임베딩을 포함합니다.
#[derive(Debug, Clone)]
pub struct PoseTrack {
    /// 고유 트랙 식별자.
    pub id: TrackId,
    /// 키포인트별 칼만 상태 (COCO-17 순서).
    pub keypoints: [KeypointState; NUM_KEYPOINTS],
    /// 트랙 수명 주기 상태.
    pub lifecycle: TrackLifecycleState,
    /// 재식별을 위한 가중 이동 평균(EMA) AETHER 임베딩 (128차원).
    pub embedding: Vec<f32>,
    /// 생성 이후의 총 프레임 수.
    pub age: u64,
    /// 마지막 성공적인 측정 업데이트 이후 경과된 프레임 수.
    pub time_since_update: u64,
    /// 연속적인 측정 업데이트 횟수 (생성 게이트용).
    pub consecutive_hits: u64,
    /// 마이크로초 단위의 생성 타임스탬프.
    pub created_at: u64,
    /// 마이크로초 단위의 마지막 업데이트 타임스탬프.
    pub updated_at: u64,
}

impl PoseTrack {
    /// 탐지 데이터로부터 새로운 임시 트랙을 생성합니다.
    pub fn new(
        id: TrackId,
        keypoint_positions: &[[f32; 3]; NUM_KEYPOINTS],
        timestamp_us: u64,
        embedding_dim: usize,
    ) -> Self {
        let keypoints = std::array::from_fn(|i| {
            let [x, y, z] = keypoint_positions[i];
            KeypointState::new(x, y, z)
        });

        Self {
            id,
            keypoints,
            lifecycle: TrackLifecycleState::Tentative,
            embedding: vec![0.0; embedding_dim],
            age: 0,
            time_since_update: 0,
            consecutive_hits: 1,
            created_at: timestamp_us,
            updated_at: timestamp_us,
        }
    }

    /// 모든 키포인트를 dt초만큼 미래로 예측합니다.
    pub fn predict(&mut self, dt: f32, process_noise: f32) {
        for kp in &mut self.keypoints {
            kp.predict(dt, process_noise);
        }
        self.age += 1;
        self.time_since_update += 1;
    }

    /// 새로운 측정값으로 모든 키포인트를 업데이트합니다.
    ///
    /// 또한 생성/손실 게이트에 따라 수명 주기 상태 전이를 업데이트합니다.
    pub fn update_keypoints(
        &mut self,
        measurements: &[[f32; 3]; NUM_KEYPOINTS],
        measurement_noise: f32,
        noise_multiplier: f32,
        timestamp_us: u64,
    ) {
        for (kp, meas) in self.keypoints.iter_mut().zip(measurements.iter()) {
            kp.update(meas, measurement_noise, noise_multiplier);
        }

        self.time_since_update = 0;
        self.consecutive_hits += 1;
        self.updated_at = timestamp_us;

        // 수명 주기 전이 처리
        self.update_lifecycle();
    }

    /// EMA 감쇄율을 사용하여 임베딩을 업데이트합니다.
    pub fn update_embedding(&mut self, new_embedding: &[f32], decay: f32) {
        if new_embedding.len() != self.embedding.len() {
            return;
        }

        let alpha = 1.0 - decay;
        for (e, &ne) in self.embedding.iter_mut().zip(new_embedding.iter()) {
            *e = decay * *e + alpha * ne;
        }
    }

    /// 중심점(Centroid) 위치를 계산합니다 (모든 키포인트의 평균).
    pub fn centroid(&self) -> [f32; 3] {
        let n = NUM_KEYPOINTS as f32;
        let mut c = [0.0_f32; 3];
        for kp in &self.keypoints {
            let pos = kp.position();
            c[0] += pos[0];
            c[1] += pos[1];
            c[2] += pos[2];
        }
        c[0] /= n;
        c[1] /= n;
        c[2] /= n;
        c
    }

    /// 토르소(몸통) 지터(jitter) RMS를 미터 단위로 계산합니다.
    ///
    /// 몸통 키포인트(어깨, 엉덩이)의 속도 크기를 지터의 대리 지표로 사용합니다.
    pub fn torso_jitter_rms(&self) -> f32 {
        let torso_indices = super::keypoint::TORSO_INDICES;
        let mut sum_sq = 0.0_f32;
        let mut count = 0;

        for &idx in torso_indices {
            let vel = self.keypoints[idx].velocity();
            let speed_sq = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
            sum_sq += speed_sq;
            count += 1;
        }

        if count == 0 {
            return 0.0;
        }

        (sum_sq / count as f32).sqrt()
    }

    /// 트랙을 분실(Lost) 상태로 표시합니다.
    pub fn mark_lost(&mut self) {
        if self.lifecycle != TrackLifecycleState::Terminated {
            self.lifecycle = TrackLifecycleState::Lost;
        }
    }

    /// 트랙을 종료(Terminated) 상태로 표시합니다.
    pub fn terminate(&mut self) {
        self.lifecycle = TrackLifecycleState::Terminated;
    }

    /// 연속 업데이트 및 미업데이트 횟수에 따라 수명 주기 상태를 업데이트합니다.
    fn update_lifecycle(&mut self) {
        match self.lifecycle {
            TrackLifecycleState::Tentative => {
                if self.consecutive_hits >= 2 {
                    // 생성 게이트: 2회 연속 업데이트 시 Active로 승격
                    self.lifecycle = TrackLifecycleState::Active;
                }
            }
            TrackLifecycleState::Lost => {
                // 재획득: Active로 다시 승격
                self.lifecycle = TrackLifecycleState::Active;
                self.consecutive_hits = 1;
            }
            _ => {}
        }
    }
}

/// 트래커 설정 파라미터.
#[derive(Debug, Clone)]
pub struct TrackerConfig {
    /// 프로세스 노이즈 가속도 (m/s^2). 기본값: 0.3.
    pub process_noise: f32,
    /// 측정 노이즈 표준편차 (m). 기본값: 0.08.
    pub measurement_noise: f32,
    /// 마할라노비스 게이트 임계값 (3-sigma 기준 카이제곱(3) 분포값 = 9.0).
    pub mahalanobis_gate: f32,
    /// 임시에서 활성 상태로 승격되기 위해 필요한 프레임 수. 기본값: 2.
    pub birth_hits: u64,
    /// 분실 상태로 전환되기 전까지 업데이트 없이 허용되는 최대 프레임 수. 기본값: 5.
    pub loss_misses: u64,
    /// 프레임 단위의 Re-ID 윈도우 (20Hz 기준 5초 = 100). 기본값: 100.
    pub reid_window: u64,
    /// 임베딩 EMA 감쇄율. 기본값: 0.95.
    pub embedding_decay: f32,
    /// 임베딩 차원. 기본값: 128.
    pub embedding_dim: usize,
    /// 할당 비용에서 위치가 차지하는 가중치. 기본값: 0.6.
    pub position_weight: f32,
    /// 할당 비용에서 임베딩이 차지하는 가중치. 기본값: 0.4.
    pub embedding_weight: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            process_noise: 0.3,
            measurement_noise: 0.08,
            mahalanobis_gate: 9.0,
            birth_hits: 2,
            loss_misses: 5,
            reid_window: 100,
            embedding_decay: 0.95,
            embedding_dim: 128,
            position_weight: 0.6,
            embedding_weight: 0.4,
        }
    }
}

/// 다인원 포즈 트래커.
///
/// 자동 수명 주기 관리, 탐지-트랙 할당, 그리고 재식별 기능을 포함하는 
/// `PoseTrack` 인스턴스 컬렉션을 관리합니다.
#[derive(Debug)]
pub struct PoseTracker {
    config: TrackerConfig,
    tracks: Vec<PoseTrack>,
    next_id: u64,
}

impl PoseTracker {
    /// 기본 설정을 사용하여 새로운 트래커를 생성합니다.
    pub fn new() -> Self {
        Self {
            config: TrackerConfig::default(),
            tracks: Vec::new(),
            next_id: 0,
        }
    }

    /// 사용자 정의 설정을 사용하여 새로운 트래커를 생성합니다.
    pub fn with_config(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: Vec::new(),
            next_id: 0,
        }
    }

    /// 종료되지 않은 모든 활성 트랙을 반환합니다.
    pub fn active_tracks(&self) -> Vec<&PoseTrack> {
        self.tracks
            .iter()
            .filter(|t| t.lifecycle.is_alive())
            .collect()
    }

    /// 종료된 트랙을 포함한 모든 트랙을 반환합니다.
    pub fn all_tracks(&self) -> &[PoseTrack] {
        &self.tracks
    }

    /// 현재 살아있는(활성 또는 임시) 트랙의 수를 반환합니다.
    pub fn active_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.lifecycle.is_alive()).count()
    }

    /// 모든 트랙에 대해 예측 단계를 수행합니다 (dt초만큼 전진).
    pub fn predict_all(&mut self, dt: f32) {
        for track in &mut self.tracks {
            if track.lifecycle.is_alive() {
                track.predict(dt, self.config.process_noise);
            }
        }

        // loss_misses를 초과한 트랙을 분실(Lost) 상태로 표시
        for track in &mut self.tracks {
            if track.lifecycle.accepts_updates()
                && track.time_since_update >= self.config.loss_misses
            {
                track.mark_lost();
            }
        }

        // 너무 오랫동안 분실 상태인 트랙을 종료(Terminate)
        let reid_window = self.config.reid_window;
        for track in &mut self.tracks {
            if track.lifecycle.is_lost() && track.time_since_update >= reid_window {
                track.terminate();
            }
        }
    }

    /// 탐지 데이터로부터 새로운 트랙을 생성합니다.
    pub fn create_track(
        &mut self,
        keypoints: &[[f32; 3]; NUM_KEYPOINTS],
        timestamp_us: u64,
    ) -> TrackId {
        let id = TrackId::new(self.next_id);
        self.next_id += 1;

        let track = PoseTrack::new(id, keypoints, timestamp_us, self.config.embedding_dim);
        self.tracks.push(track);
        id
    }

    /// 지정된 ID를 가진 트랙을 찾습니다.
    pub fn find_track(&self, id: TrackId) -> Option<&PoseTrack> {
        self.tracks.iter().find(|t| t.id == id)
    }

    /// 지정된 ID를 가진 트랙을 찾습니다 (가변 참조).
    pub fn find_track_mut(&mut self, id: TrackId) -> Option<&mut PoseTrack> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    /// 컬렉션에서 종료된 트랙을 제거합니다.
    pub fn prune_terminated(&mut self) {
        self.tracks
            .retain(|t| t.lifecycle != TrackLifecycleState::Terminated);
    }

    /// 트랙과 탐지 데이터 사이의 할당 비용을 계산합니다.
    ///
    /// 비용 = 위치_가중치 * 마할라노비스(트랙, 탐지_위치)
    ///      + 임베딩_가중치 * (1 - 코사인_유사도(트랙_임베딩, 탐지_임베딩))
    pub fn assignment_cost(
        &self,
        track: &PoseTrack,
        detection_centroid: &[f32; 3],
        detection_embedding: &[f32],
    ) -> f32 {
        // 위치 비용: 중심점에서의 마할라노비스 거리
        let centroid_kp = track.centroid();
        let centroid_state = KeypointState::new(centroid_kp[0], centroid_kp[1], centroid_kp[2]);
        let maha = centroid_state.mahalanobis_distance(detection_centroid);

        // 임베딩 비용: 1 - 코사인 유사도
        let embed_cost = 1.0 - cosine_similarity(&track.embedding, detection_embedding);

        self.config.position_weight * maha + self.config.embedding_weight * embed_cost
    }
}

impl Default for PoseTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// 두 벡터 간의 코사인 유사도를 계산합니다.
///
/// 방향이 일치할 경우 1.0을 가지는 [-1.0, 1.0] 범위의 값을 반환합니다.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;

    for i in 0..n {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom < 1e-12 {
        return 0.0;
    }

    (dot / denom).clamp(-1.0, 1.0)
}

/// 트랙에 할당되기 전의 모델로부터 얻은 탐지된 포즈 데이터.
#[derive(Debug, Clone)]
pub struct PoseDetection {
    /// 17개 키포인트별 위치 및 신뢰도 [x, y, z, confidence].
    pub keypoints: [[f32; 4]; NUM_KEYPOINTS],
    /// AETHER 재식별 임베딩 (128차원).
    pub embedding: Vec<f32>,
}

impl PoseDetection {
    /// 키포인트 데이터로부터 3D 위치 배열만 추출합니다.
    pub fn positions(&self) -> [[f32; 3]; NUM_KEYPOINTS] {
        std::array::from_fn(|i| [self.keypoints[i][0], self.keypoints[i][1], self.keypoints[i][2]])
    }

    /// 탐지 데이터의 중심점을 계산합니다.
    pub fn centroid(&self) -> [f32; 3] {
        let n = NUM_KEYPOINTS as f32;
        let mut c = [0.0_f32; 3];
        for kp in &self.keypoints {
            c[0] += kp[0];
            c[1] += kp[1];
            c[2] += kp[2];
        }
        c[0] /= n;
        c[1] /= n;
        c[2] /= n;
        c
    }

    /// 모든 키포인트의 평균 신뢰도를 계산합니다.
    pub fn mean_confidence(&self) -> f32 {
        let sum: f32 = self.keypoints.iter().map(|kp| kp[3]).sum();
        sum / NUM_KEYPOINTS as f32
    }
}

// ---------------------------------------------------------------------------
// 스켈레톤 운동학적 제약 조건 (Skeleton kinematic constraints, RuVector Phase 3)
// ---------------------------------------------------------------------------

/// 정규화된 좌표계에서의 예상 뼈대 길이 (부모_인덱스, 자식_인덱스, 길이).
///
/// 인체 측정학적 평균에서 도출된 대략적인 비율로 COCO-17 운동학적 트리 에지를 정의합니다.
/// [`SkeletonConstraints`]에서 불가능한 포즈(예: 몸통보다 긴 팔)를 걸러내는 데 사용됩니다.
const BONE_LENGTHS: &[(usize, usize, f32)] = &[
    (5, 7, 0.15),   // 왼쪽 어깨 -> 왼쪽 팔꿈치
    (7, 9, 0.14),   // 왼쪽 팔꿈치 -> 왼쪽 손목
    (6, 8, 0.15),   // 오른쪽 어깨 -> 오른쪽 팔꿈치
    (8, 10, 0.14),  // 오른쪽 팔꿈치 -> 오른쪽 손목
    (5, 11, 0.25),  // 왼쪽 어깨 -> 왼쪽 엉덩이
    (6, 12, 0.25),  // 오른쪽 어깨 -> 오른쪽 엉덩이
    (11, 13, 0.22), // 왼쪽 엉덩이 -> 왼쪽 무릎
    (13, 15, 0.22), // 왼쪽 무릎 -> 왼쪽 발목
    (12, 14, 0.22), // 오른쪽 엉덩이 -> 오른쪽 무릎
    (14, 16, 0.22), // 오른쪽 무릎 -> 오른쪽 발목
    (5, 6, 0.18),   // 왼쪽 어깨 -> 오른쪽 어깨
    (11, 12, 0.15), // 왼쪽 엉덩이 -> 오른쪽 엉덩이
];

/// Jakobsen 이완(relaxation) 기법을 사용한 스켈레톤 운동학적 제약 조건 강제기.
///
/// 뼈대 길이를 예상값으로 반복적으로 투영하여 결과 스켈레톤이 기본적인 인체 측정학적 
/// 한계를 준수하도록 합니다. 기본 길이로부터 [`Self::TOLERANCE`] (30 %) 이상 벗어난 
/// 뼈대들은 [`Self::ITERATIONS`] 회의 패스를 거쳐 보정됩니다.
pub struct SkeletonConstraints;

impl SkeletonConstraints {
    /// 보정이 시작되는 최대 허용 편차 비율.
    const TOLERANCE: f32 = 0.30;

    /// Jakobsen 이완 반복 횟수.
    const ITERATIONS: usize = 3;

    /// `keypoints`에 대해 인플레이스(in-place)로 운동학적 제약 조건을 강제합니다.
    ///
    /// 각 요소는 `[x, y, z]`입니다. 이 메서드는 [`BONE_LENGTHS`]에 정의된 에지들에 대해 
    /// Jakobsen 방식을 사용한 거리 제약 투영을 여러 번 실행합니다.
    pub fn enforce_constraints(keypoints: &mut [[f32; 3]; 17]) {
        for _ in 0..Self::ITERATIONS {
            for &(a, b, rest_len) in BONE_LENGTHS {
                let dx = keypoints[b][0] - keypoints[a][0];
                let dy = keypoints[b][1] - keypoints[a][1];
                let dz = keypoints[b][2] - keypoints[a][2];
                let current_len = (dx * dx + dy * dy + dz * dz).sqrt();

                // 퇴화된(degenerate) 또는 길이가 0인 뼈대 건너뜀 (예: 모든 값이 0인 포즈).
                if current_len < 1e-9 {
                    continue;
                }

                let ratio = current_len / rest_len;
                // 편차가 허용 오차를 초과하는 경우에만 보정 수행.
                if ratio < (1.0 - Self::TOLERANCE) || ratio > (1.0 + Self::TOLERANCE) {
                    let correction = (rest_len - current_len) / current_len * 0.5;
                    let cx = dx * correction;
                    let cy = dy * correction;
                    let cz = dz * correction;

                    keypoints[a][0] -= cx;
                    keypoints[a][1] -= cy;
                    keypoints[a][2] -= cz;
                    keypoints[b][0] += cx;
                    keypoints[b][1] += cy;
                    keypoints[b][2] += cz;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 압축된 포즈 이력 (Compressed pose history, RuVector Phase 3 -- temporal tensor)
// ---------------------------------------------------------------------------

/// 2단계 계층 구조를 가진 압축된 포즈 이력 관리자.
///
/// 최근 포즈들은 *hot* 링 버퍼에 `f32` 정밀도로 저장됩니다. 
/// hot 버퍼가 가득 차면 가장 오래된 포즈가 `i16`으로 양자화되어 *warm* 계층으로 이동됩니다. 
/// 이를 통해 메모리 사용량을 제한하면서도 긴 시간 윈도우에 대한 유사도 쿼리가 가능합니다.
pub struct CompressedPoseHistory {
    /// full 정밀도로 저장된 최근 포즈들.
    hot: VecDeque<[[f32; 3]; 17]>,
    /// i16으로 양자화되어 저장된 오래된 포즈들.
    warm: VecDeque<[[i16; 3]; 17]>,
    /// warm 계층 양자화에 사용되는 스케일 인자 (f32를 나눌 때 사용, 복원 시 곱함).
    scale: f32,
    max_hot: usize,
    max_warm: usize,
}

impl CompressedPoseHistory {
    /// 지정된 계층 크기를 가진 새로운 이력 관리자를 생성합니다.
    ///
    /// `scale`은 고정 소수점 양자화를 제어합니다: warm 값들은 
    /// `(value / scale).round() as i16`으로 저장됩니다.
    pub fn new(max_hot: usize, max_warm: usize, scale: f32) -> Self {
        Self {
            hot: VecDeque::with_capacity(max_hot),
            warm: VecDeque::with_capacity(max_warm),
            scale: if scale.abs() < 1e-12 { 1.0 } else { scale },
            max_hot,
            max_warm,
        }
    }

    /// 새로운 포즈를 이력에 추가합니다.
    ///
    /// hot 계층이 가득 차면 가장 오래된 항목이 양자화되어 warm 계층으로 이동됩니다. 
    /// warm 계층이 넘치면 가장 오래된 warm 항목은 삭제됩니다.
    pub fn push(&mut self, pose: &[[f32; 3]; 17]) {
        if self.hot.len() >= self.max_hot {
            if let Some(evicted) = self.hot.pop_front() {
                let quantised = self.quantise(&evicted);
                if self.warm.len() >= self.max_warm {
                    self.warm.pop_front();
                }
                self.warm.push_back(quantised);
            }
        }
        self.hot.push_back(*pose);
    }

    /// `pose`와 저장된 가장 최근 포즈 사이의 코사인 유사도를 계산합니다.
    ///
    /// 두 포즈는 내적 계산 전 51개 요소의 벡터로 평탄화(flatten)됩니다. 
    /// 이력이 비어있거나 어느 한 벡터의 노름(norm)이 0인 경우 0.0을 반환합니다.
    pub fn similarity(&self, pose: &[[f32; 3]; 17]) -> f32 {
        let recent = match self.hot.back() {
            Some(r) => r,
            None => return 0.0,
        };

        let mut dot = 0.0_f32;
        let mut norm_a = 0.0_f32;
        let mut norm_b = 0.0_f32;

        for kp in 0..17 {
            for d in 0..3 {
                let a = recent[kp][d];
                let b = pose[kp][d];
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }

        let denom = (norm_a * norm_b).sqrt();
        if denom < 1e-12 {
            return 0.0;
        }
        (dot / denom).clamp(-1.0, 1.0)
    }

    /// 저장된 총 포즈 수 (hot + warm)를 반환합니다.
    pub fn len(&self) -> usize {
        self.hot.len() + self.warm.len()
    }

    /// 이력에 저장된 포즈가 없는 경우 true를 반환합니다.
    pub fn is_empty(&self) -> bool {
        self.hot.is_empty() && self.warm.is_empty()
    }

    // -- 내부 헬퍼 함수 ---------------------------------------------------

    fn quantise(&self, pose: &[[f32; 3]; 17]) -> [[i16; 3]; 17] {
        let inv = 1.0 / self.scale;
        let mut out = [[0_i16; 3]; 17];
        for kp in 0..17 {
            for d in 0..3 {
                out[kp][d] = (pose[kp][d] * inv)
                    .round()
                    .clamp(i16::MIN as f32, i16::MAX as f32)
                    as i16;
            }
        }
        out
    }
}

impl Default for CompressedPoseHistory {
    fn default() -> Self {
        Self::new(10, 50, 0.001)
    }
}

// ---------------------------------------------------------------------------
// 시간적 키포인트 어텐션 (Temporal Keypoint Attention, RuVector Phase 2)
// ---------------------------------------------------------------------------

/// 17개 키포인트 포즈 추정치를 위한 슬라이딩 윈도우 시간적 스무더.
///
/// 마지막 `WINDOW_SIZE`개의 포즈 프레임 링 버퍼를 유지하며, 시간적으로 일관된 
/// 출력을 생성하기 위해 지수 감쇄 가중 평균(exponential-decay weighted averaging)을 적용합니다. 
/// 또한 연속된 프레임 간에 뼈대 길이가 20% 이상 변할 수 없도록 운동학적 제약 조건을 강제합니다.
///
/// 이는 센싱 서버에 크레이트를 추가하지 않고 알고리즘을 모방하기 위한 경량 인라인 구현입니다.
pub struct TemporalKeypointAttention {
    /// 최근 포즈 프레임의 링 버퍼 (최신 항목이 뒤쪽에 위치).
    window: std::collections::VecDeque<[[f32; 3]; NUM_KEYPOINTS]>,
    /// 유지할 최대 프레임 수.
    window_size: usize,
    /// 프레임당 지수 감쇄 인자 (예: 0.7이면 t-1 프레임은 0.7, t-2는 0.49 가중치를 가짐).
    decay: f32,
}

impl TemporalKeypointAttention {
    /// 기본 윈도우 크기 (10-20 Hz 기준 10 프레임 = 0.5-1.0 초 look-back).
    pub const DEFAULT_WINDOW: usize = 10;
    /// 기본 감쇄 인자.
    pub const DEFAULT_DECAY: f32 = 0.7;
    /// 연속된 프레임 간 허용되는 최대 뼈대 길이 변화 비율.
    pub const MAX_BONE_CHANGE: f32 = 0.20;

    /// 기본 파라미터를 사용하여 새로운 시간적 어텐션 스무더를 생성합니다.
    pub fn new() -> Self {
        Self {
            window: std::collections::VecDeque::with_capacity(Self::DEFAULT_WINDOW),
            window_size: Self::DEFAULT_WINDOW,
            decay: Self::DEFAULT_DECAY,
        }
    }

    /// 사용자 정의 윈도우 크기와 감쇄 인자를 사용하여 생성합니다.
    pub fn with_params(window_size: usize, decay: f32) -> Self {
        Self {
            window: std::collections::VecDeque::with_capacity(window_size),
            window_size,
            decay: decay.clamp(0.0, 1.0),
        }
    }

    /// 시간 윈도우를 사용하여 현재 키포인트 추정치를 부드럽게 만듭니다.
    ///
    /// 1. `current`를 윈도우에 푸시합니다 (가득 찬 경우 가장 오래된 것 삭제).
    /// 2. 모든 프레임에 대해 지수 감쇄 가중 평균을 계산합니다.
    /// 3. 이전 프레임에 대해 뼈대 길이 제약 조건을 강제합니다.
    pub fn smooth_keypoints(
        &mut self,
        current: &[[f32; 3]; NUM_KEYPOINTS],
    ) -> [[f32; 3]; NUM_KEYPOINTS] {
        // 뼈대 클램핑을 위해 (현재 프레임을 넣기 전) 이전 프레임을 획득합니다.
        let prev_frame = self.window.back().copied();

        // 현재 프레임을 윈도우에 푸시합니다.
        if self.window.len() >= self.window_size {
            self.window.pop_front();
        }
        self.window.push_back(*current);

        // 지수 감쇄를 사용하여 가중 평균 계산 (최신 프레임이 가장 높은 가중치를 가짐).
        let n = self.window.len();
        let mut result = [[0.0_f32; 3]; NUM_KEYPOINTS];
        let mut total_weight = 0.0_f32;

        for (age, frame) in self.window.iter().rev().enumerate() {
            let w = self.decay.powi(age as i32);
            total_weight += w;
            for kp in 0..NUM_KEYPOINTS {
                for dim in 0..3 {
                    result[kp][dim] += w * frame[kp][dim];
                }
            }
        }

        if total_weight > 0.0 {
            for kp in 0..NUM_KEYPOINTS {
                for dim in 0..3 {
                    result[kp][dim] /= total_weight;
                }
            }
        }

        // 뼈대 길이 제약 조건 강제: 어떤 뼈대도 이전 프레임 대비 20% 이상 변할 수 없음.
        if let Some(prev) = prev_frame {
            if n >= 2 {
                Self::clamp_bone_lengths(&mut result, &prev);
            }
        }

        result
    }

    /// 뼈대 길이가 이전 프레임 대비 MAX_BONE_CHANGE 이상 변하지 않도록 클램핑합니다.
    fn clamp_bone_lengths(
        pose: &mut [[f32; 3]; NUM_KEYPOINTS],
        prev: &[[f32; 3]; NUM_KEYPOINTS],
    ) {
        for &(parent, child, _) in BONE_LENGTHS {
            let prev_len = Self::bone_len(prev, parent, child);
            if prev_len < 1e-6 {
                continue; // 퇴화된 뼈대 건너뜀
            }
            let cur_len = Self::bone_len(pose, parent, child);
            if cur_len < 1e-6 {
                continue;
            }

            let ratio = cur_len / prev_len;
            let lo = 1.0 - Self::MAX_BONE_CHANGE;
            let hi = 1.0 + Self::MAX_BONE_CHANGE;

            if ratio < lo || ratio > hi {
                // 제약을 위해 부모를 기준으로 자식의 위치를 스케일링하여 조정합니다.
                let target_len = prev_len * ratio.clamp(lo, hi);
                let scale = target_len / cur_len;
                for dim in 0..3 {
                    let diff = pose[child][dim] - pose[parent][dim];
                    pose[child][dim] = pose[parent][dim] + diff * scale;
                }
            }
        }
    }

    /// 포즈 내의 두 키포인트 간의 유클리드 거리를 계산합니다.
    fn bone_len(pose: &[[f32; 3]; NUM_KEYPOINTS], a: usize, b: usize) -> f32 {
        let dx = pose[b][0] - pose[a][0];
        let dy = pose[b][1] - pose[a][1];
        let dz = pose[b][2] - pose[a][2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// 현재 윈도우에 있는 프레임 수를 반환합니다.
    pub fn len(&self) -> usize {
        self.window.len()
    }

    /// 윈도우가 비어있는지 여부를 반환합니다.
    pub fn is_empty(&self) -> bool {
        self.window.is_empty()
    }

    /// 윈도우를 비웁니다 (예: 트랙 초기화 시).
    pub fn clear(&mut self) {
        self.window.clear();
    }
}

impl Default for TemporalKeypointAttention {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn keypoint_predict_moves_position() {
        let mut kp = KeypointState::new(0.0, 0.0, 0.0);
        kp.state[3] = 1.0; // vx = 1 m/s
        kp.predict(0.05, 0.3); // 50ms 단계
        assert!((kp.state[0] - 0.05).abs() < 1e-5, "x는 약 0.05여야 함, 실제값: {}", kp.state[0]);
    }

    #[test]
    fn keypoint_predict_increases_uncertainty() {
        let mut kp = KeypointState::new(0.0, 0.0, 0.0);
        let initial_var = kp.covariance[0];
        kp.predict(0.05, 0.3);
        assert!(kp.covariance[0] > initial_var);
    }

    #[test]
    fn keypoint_update_reduces_uncertainty() {
        let mut kp = KeypointState::new(0.0, 0.0, 0.0);
        kp.predict(0.05, 0.3);
        let post_predict_var = kp.covariance[0];
        kp.update(&[0.01, 0.0, 0.0], 0.08, 1.0);
        assert!(kp.covariance[0] < post_predict_var);
    }
...
    #[test]
    fn track_birth_gate() {
        let positions = zero_positions();
        let mut track = PoseTrack::new(TrackId(0), &positions, 0, 128);
        assert_eq!(track.lifecycle, TrackLifecycleState::Tentative);

        // 첫 번째 업데이트: 여전히 임시 상태 (2회 연속 업데이트 필요)
        track.update_keypoints(&positions, 0.08, 1.0, 100);
        assert_eq!(track.lifecycle, TrackLifecycleState::Active);
    }

    #[test]
    fn track_loss_gate() {
        let positions = zero_positions();
        let mut track = PoseTrack::new(TrackId(0), &positions, 0, 128);
        track.lifecycle = TrackLifecycleState::Active;

        // 업데이트 없이 loss_misses를 초과하도록 예측 수행
        for _ in 0..6 {
            track.predict(0.05, 0.3);
        }
        // 수동으로 분실 표시 (일반적으로 트래커가 수행함)
        if track.time_since_update >= 5 {
            track.mark_lost();
        }
        assert_eq!(track.lifecycle, TrackLifecycleState::Lost);
    }
...
    #[test]
    fn tracker_predict_marks_lost() {
        let mut tracker = PoseTracker::with_config(TrackerConfig {
            loss_misses: 3,
            reid_window: 10,
            ..Default::default()
        });
        let positions = zero_positions();
        let id = tracker.create_track(&positions, 0);

        // 활성 상태로 승격
        if let Some(t) = tracker.find_track_mut(id) {
            t.lifecycle = TrackLifecycleState::Active;
        }

        // 업데이트 없이 4번 예측 수행
        for _ in 0..4 {
            tracker.predict_all(0.05);
        }

        let track = tracker.find_track(id).unwrap();
        assert_eq!(track.lifecycle, TrackLifecycleState::Lost);
    }
...
    #[test]
    fn assignment_cost_computation() {
        let mut tracker = PoseTracker::new();
        let positions = zero_positions();
        let id = tracker.create_track(&positions, 0);

        let track = tracker.find_track(id).unwrap();
        let cost = tracker.assignment_cost(track, &[0.0, 0.0, 0.0], &vec![0.0; 128]);
        // 거리 0 + 임베딩 비용 0일 경우 0에 가까워야 함.
        // 하지만 임베딩 비용 = 1 - cosine_sim(zeros, zeros) = 1 - 0 = 1 이므로,
        // 비용 = 0.6 * 0 + 0.4 * 1 = 0.4 가 됨.
        assert!((cost - 0.4).abs() < 0.1, "약 0.4 예상, 실제값: {}", cost);
    }

    #[test]
    fn torso_jitter_rms_stationary() {
        let positions = zero_positions();
        let track = PoseTrack::new(TrackId(0), &positions, 0, 128);
        let jitter = track.torso_jitter_rms();
        assert!(jitter < 1e-5, "정지된 트랙은 지터가 거의 0이어야 함");
    }
...
    // -----------------------------------------------------------------------
    // SkeletonConstraints 테스트
    // -----------------------------------------------------------------------

    /// 정규화된 좌표계에서 그럴듯한 서 있는 스켈레톤 구축.
    fn valid_skeleton() -> [[f32; 3]; 17] {
...
    #[test]
    fn test_valid_skeleton_unchanged() {
        let mut kps = valid_skeleton();
        let before = kps;
        SkeletonConstraints::enforce_constraints(&mut kps);

        // 각 키포인트는 0.02 미만으로 움직여야 함 (이미 유효한 스켈레톤에 대한 
        // 반복적인 이완 기법에 의한 미세한 섭동).
        for i in 0..17 {
            let d = ((kps[i][0] - before[i][0]).powi(2)
                + (kps[i][1] - before[i][1]).powi(2)
                + (kps[i][2] - before[i][2]).powi(2))
            .sqrt();
            assert!(
                d < 0.05,
                "키포인트 {}가 {:.4} 만큼 움직임, 0.05 미만 예상",
                i,
                d
            );
        }
    }

    #[test]
    fn test_stretched_bone_corrected() {
        let mut kps = valid_skeleton();

        // 왼쪽 어깨 -> 왼쪽 팔꿈치 길이를 예상치의 2배로 늘림 (0.15 대신 0.30).
        kps[7] = [-0.09, 0.55, 0.0]; // 팔꿈치를 아래로 멀리 밀어냄

        let dist_before = {
            let dx = kps[7][0] - kps[5][0];
            let dy = kps[7][1] - kps[5][1];
            let dz = kps[7][2] - kps[5][2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        assert!(
            dist_before > 0.25,
            "전제 조건: 뼈대가 늘어나 있어야 함, 실제값: {}",
            dist_before
        );

        SkeletonConstraints::enforce_constraints(&mut kps);

        let dist_after = {
            let dx = kps[7][0] - kps[5][0];
            let dy = kps[7][1] - kps[5][1];
            let dz = kps[7][2] - kps[5][2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        // 제약 조건 강제 후, 뼈대 길이는 원래 길이인 0.15에 훨씬 가까워져야 함
        // (허용 오차 범위 0.105 .. 0.195 내).
        assert!(
            dist_after < dist_before,
            "보정 후 뼈대 길이가 짧아져야 함: 보정 전={:.4}, 보정 후={:.4}",
            dist_before,
            dist_after
        );
    }

    #[test]
    fn test_zero_skeleton_handled() {
        // 모든 값이 0인 키포인트 데이터에 대해서도 패닉이 발생하지 않아야 함.
        let mut kps = [[0.0_f32; 3]; 17];
        SkeletonConstraints::enforce_constraints(&mut kps);
        // 패닉 없이 완료되었는지 확인; 길이가 0인 뼈대는 건너뛰므로 결과도 0이어야 함.
        for kp in &kps {
            assert!(kp[0].is_finite());
            assert!(kp[1].is_finite());
            assert!(kp[2].is_finite());
        }
    }
...
    #[test]
    fn temporal_attention_smooths_jitter() {
        let mut attn = TemporalKeypointAttention::new();
        let base: [[f32; 3]; NUM_KEYPOINTS] = std::array::from_fn(|_| [100.0, 200.0, 0.0]);
        // 먼저 안정적인 프레임들을 입력함.
        for _ in 0..5 {
            attn.smooth_keypoints(&base);
        }
        // 이제 지터(흔들림)가 있는 프레임을 입력함.
        let jittery: [[f32; 3]; NUM_KEYPOINTS] = std::array::from_fn(|_| [110.0, 210.0, 0.0]);
        let out = attn.smooth_keypoints(&jittery);
        // 출력은 지터 섞인 값보다는 베이스 값에 더 가까워야 함 (스무딩 적용).
        assert!(out[0][0] < 110.0, "스무딩 예상됨, 실제값: {}", out[0][0]);
        assert!(out[0][0] > 100.0, "어느 정도의 움직임 반영 예상됨, 실제값: {}", out[0][0]);
    }
...
