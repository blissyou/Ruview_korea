//! 움직임 이전의 의도 선행 신호(Intention Lead Signal) 감지 모듈.
//!
//! 가시적인 움직임이 시작되기 200-500ms 전에 발생하는 예측적 자세 조절(APAs)을 
//! 감지합니다. 임베딩 공간 내에서 AETHER 임베딩의 궤적을 분석하여 작동합니다: 
//! 사람이 발을 떼거나 손을 뻗기 전, 체중 이동은 임베딩 공간에서 
//! 속도와 가속도로 나타나는 미세한 CSI 변화를 만들어냅니다.
//!
//! # 알고리즘
//! 1. 최근 임베딩들의 슬라이딩 윈도우 유지 (20 Hz 기준 2초 = 40 프레임)
//! 2. 임베딩 공간에서의 속도(1차 미분)와 가속도(2차 미분) 계산
//! 3. 속도는 여전히 낮지만 가속도가 임계값을 초과하는 시점 감지
//!    (신체가 힘을 가하거나 이동 중이지만 아직 위치 변화는 없는 상태)
//! 4. 예상 움직임 시작 시간(Lead time)이 포함된 선행 신호 출력
//!
//! # 참고 문헌
//! - ADR-030 티어 3: 의도 선행 신호
//! - Massion (1992), "Movement, posture and equilibrium: Interaction
//!   and coordination" Progress in Neurobiology

use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 의도 감지 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum IntentionError {
    /// 미분 계산을 위한 임베딩 이력 부족.
    #[error("이력 부족: 최소 {needed} 프레임 필요, {got} 프레임 보유")]
    InsufficientHistory { needed: usize, got: usize },

    /// 임베딩 차원 불일치.
    #[error("임베딩 차원 불일치: 예상치는 {expected}이나, {got} 보유")]
    DimensionMismatch { expected: usize, got: usize },

    /// 유효하지 않은 설정.
    #[error("유효하지 않은 설정: {0}")]
    InvalidConfig(String),
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 의도 감지기 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct IntentionConfig {
    /// 임베딩 차원 (일반적으로 128).
    pub embedding_dim: usize,
    /// 프레임 단위의 슬라이딩 윈도우 크기 (20Hz 기준 2초 = 40 프레임).
    pub window_size: usize,
    /// Hz 단위의 샘플링 속도.
    pub sample_rate_hz: f64,
    /// 움직임 이전 감지를 위한 가속도 임계값 (임베딩 공간 단위/s^2).
    pub acceleration_threshold: f64,
    /// 선행 신호를 위한 최대 속도 (이 값 미만이어야 여전히 준비 중인 것으로 간주).
    pub max_pre_movement_velocity: f64,
    /// 선행 신호를 트리거하기 위해 가속도가 유지되어야 하는 최소 프레임 수.
    pub min_sustained_frames: usize,
    /// 선행 시간 윈도우: 움직임 발생 전 최대 몇 초까지 플래그를 표시할지 설정.
    pub max_lead_time_s: f64,
}

impl Default for IntentionConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 128,
            window_size: 40,
            sample_rate_hz: 20.0,
            acceleration_threshold: 0.5,
            max_pre_movement_velocity: 2.0,
            min_sustained_frames: 4,
            max_lead_time_s: 0.5,
        }
    }
}

// ---------------------------------------------------------------------------
// 선행 신호 결과
// ---------------------------------------------------------------------------

/// 움직임 이전의 선행 신호 정보.
#[derive(Debug, Clone)]
pub struct LeadSignal {
    /// 움직임 이전 신호가 감지되었는지 여부.
    pub detected: bool,
    /// 감지에 대한 신뢰도 (0.0 ~ 1.0).
    pub confidence: f64,
    /// 움직임 시작까지 남은 예상 시간 (초).
    pub estimated_lead_time_s: f64,
    /// 현재 임베딩 공간에서의 속도 크기.
    pub velocity_magnitude: f64,
    /// 현재 임베딩 공간에서의 가속도 크기.
    pub acceleration_magnitude: f64,
    /// 가속도가 지속된 연속 프레임 수.
    pub sustained_frames: usize,
    /// 이 감지의 마이크로초 단위 타임스탬프.
    pub timestamp_us: u64,
    /// 가속도의 주된 방향 (임베딩 공간의 첫 3차원 단위 벡터).
    pub direction_hint: [f64; 3],
}

/// 단일 프레임의 궤적 상태.
#[derive(Debug, Clone)]
struct TrajectoryPoint {
    embedding: Vec<f64>,
    timestamp_us: u64,
}

// ---------------------------------------------------------------------------
// 의도 감지기
// ---------------------------------------------------------------------------

/// 움직임 이전의 의도 선행 신호 감지기.
///
/// 임베딩의 슬라이딩 윈도우를 유지하고 임베딩 공간에서의 속도와 
/// 가속도를 계산하여, 실제 움직임 시작 전의 예측적 자세 조절을 감지합니다.
#[derive(Debug)]
pub struct IntentionDetector {
    config: IntentionConfig,
    /// 최근 궤적 포인트들의 슬라이딩 윈도우.
    history: VecDeque<TrajectoryPoint>,
    /// 움직임 이전 시그니처가 나타난 연속 프레임 수.
    sustained_count: usize,
    /// 처리된 총 프레임 수.
    total_frames: u64,
}

impl IntentionDetector {
    /// 새로운 의도 감지기를 생성합니다.
    pub fn new(config: IntentionConfig) -> Result<Self, IntentionError> {
        if config.embedding_dim == 0 {
            return Err(IntentionError::InvalidConfig(
                "embedding_dim은 0보다 커야 합니다".into(),
            ));
        }
        if config.window_size < 3 {
            return Err(IntentionError::InvalidConfig(
                "2차 미분을 위해 window_size는 최소 3 이상이어야 합니다".into(),
            ));
        }
        Ok(Self {
            history: VecDeque::with_capacity(config.window_size),
            config,
            sustained_count: 0,
            total_frames: 0,
        })
    }

    /// 새로운 임베딩을 입력하고 움직임 이전 신호를 확인합니다.
    ///
    /// `embedding`은 현재 프레임의 AETHER 임베딩입니다.
    /// 선행 신호 결과를 반환합니다.
    pub fn update(
        &mut self,
        embedding: &[f32],
        timestamp_us: u64,
    ) -> Result<LeadSignal, IntentionError> {
        if embedding.len() != self.config.embedding_dim {
            return Err(IntentionError::DimensionMismatch {
                expected: self.config.embedding_dim,
                got: embedding.len(),
            });
        }

        self.total_frames += 1;

        // 궤적 분석을 위해 f64로 변환
        let emb_f64: Vec<f64> = embedding.iter().map(|&x| x as f64).collect();

        // 이력에 추가
        if self.history.len() >= self.config.window_size {
            self.history.pop_front();
        }
        self.history.push_back(TrajectoryPoint {
            embedding: emb_f64,
            timestamp_us,
        });

        // 2차 미분을 위해 최소 3개의 포인트 필요
        if self.history.len() < 3 {
            return Ok(LeadSignal {
                detected: false,
                confidence: 0.0,
                estimated_lead_time_s: 0.0,
                velocity_magnitude: 0.0,
                acceleration_magnitude: 0.0,
                sustained_frames: 0,
                timestamp_us,
                direction_hint: [0.0; 3],
            });
        }

        // 속도와 가속도 계산
        let n = self.history.len();
        let dt = 1.0 / self.config.sample_rate_hz;

        // 속도: (embedding[n-1] - embedding[n-2]) / dt
        let velocity = embedding_diff(
            &self.history[n - 1].embedding,
            &self.history[n - 2].embedding,
            dt,
        );
        let velocity_mag = l2_norm_f64(&velocity);

        // 가속도: (velocity[n-1] - velocity[n-2]) / dt
        // 근사치: (emb[n-1] - 2*emb[n-2] + emb[n-3]) / dt^2
        let acceleration = embedding_second_diff(
            &self.history[n - 1].embedding,
            &self.history[n - 2].embedding,
            &self.history[n - 3].embedding,
            dt,
        );
        let accel_mag = l2_norm_f64(&acceleration);

        // 움직임 이전 감지 로직:
        // 높은 가속도 + 낮은 속도 = 신체가 힘을 싣거나 조절 중이지만 아직 이동 전임
        let is_pre_movement = accel_mag > self.config.acceleration_threshold
            && velocity_mag < self.config.max_pre_movement_velocity;

        if is_pre_movement {
            self.sustained_count += 1;
        } else {
            self.sustained_count = 0;
        }

        let detected = self.sustained_count >= self.config.min_sustained_frames;

        // 현재 가속도와 속도를 기반으로 선행 시간 추정
        let estimated_lead = if detected && accel_mag > 1e-10 {
            // 속도가 임계값에 도달할 때까지의 시간: t = (v_thresh - v) / a
            let remaining = (self.config.max_pre_movement_velocity - velocity_mag) / accel_mag;
            remaining.clamp(0.0, self.config.max_lead_time_s)
        } else {
            0.0
        };

        // 가속도가 임계값을 얼마나 명확하게 초과하는지에 따른 신뢰도 계산
        let confidence = if detected {
            let ratio = accel_mag / self.config.acceleration_threshold;
            (ratio - 1.0).clamp(0.0, 1.0)
                * (self.sustained_count as f64 / self.config.min_sustained_frames as f64).min(1.0)
        } else {
            0.0
        };

        // 가속도의 첫 3차원으로부터 얻은 방향 힌트
        let direction_hint = [
            acceleration.first().copied().unwrap_or(0.0),
            acceleration.get(1).copied().unwrap_or(0.0),
            acceleration.get(2).copied().unwrap_or(0.0),
        ];

        Ok(LeadSignal {
            detected,
            confidence,
            estimated_lead_time_s: estimated_lead,
            velocity_magnitude: velocity_mag,
            acceleration_magnitude: accel_mag,
            sustained_frames: self.sustained_count,
            timestamp_us,
            direction_hint,
        })
    }

    /// 감지기 상태를 초기화합니다.
    pub fn reset(&mut self) {
        self.history.clear();
        self.sustained_count = 0;
    }

    /// 이력에 있는 프레임 수를 반환합니다.
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// 처리된 총 프레임 수를 반환합니다.
    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }
}

// ---------------------------------------------------------------------------
// 유틸리티 함수
// ---------------------------------------------------------------------------

/// 두 임베딩 벡터의 1차 차분을 dt로 나눈 값을 계산합니다.
fn embedding_diff(a: &[f64], b: &[f64], dt: f64) -> Vec<f64> {
    a.iter()
        .zip(b.iter())
        .map(|(&ai, &bi)| (ai - bi) / dt)
        .collect()
}

/// 2차 차분을 계산합니다: (a - 2b + c) / dt^2.
fn embedding_second_diff(a: &[f64], b: &[f64], c: &[f64], dt: f64) -> Vec<f64> {
    let dt2 = dt * dt;
    a.iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((&ai, &bi), &ci)| (ai - 2.0 * bi + ci) / dt2)
        .collect()
}

/// f64 슬라이스의 L2 노름을 계산합니다.
fn l2_norm_f64(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_creation() {
        let config = make_config();
        let detector = IntentionDetector::new(config).unwrap();
        assert_eq!(detector.history_len(), 0);
        assert_eq!(detector.total_frames(), 0);
    }
...
    #[test]
    fn test_static_scene_no_detection() {
        let config = make_config();
        let mut detector = IntentionDetector::new(config).unwrap();

        for frame in 0..20 {
            let signal = detector
                .update(&static_embedding(), frame * 50_000)
                .unwrap();
            assert!(
                !signal.detected,
                "정적인 장면은 감지를 유발해서는 안 됨"
            );
        }
    }

    #[test]
    fn test_gradual_acceleration_detected() {
        let mut config = make_config();
        config.acceleration_threshold = 100.0; // 테스트를 위해 낮은 임계값 설정
        config.max_pre_movement_velocity = 100000.0;
        config.min_sustained_frames = 2;

        let mut detector = IntentionDetector::new(config).unwrap();

        // 점진적으로 가속되는 임베딩 입력
        // 위치 = 0.5 * a * t^2 이므로, 임베딩은 이차함수적으로 변화함
        let mut any_detected = false;
        for frame in 0..30_u64 {
            let t = frame as f32 * 0.05;
            let pos = 50.0 * t * t; // 가속도 = 100 units/s^2
            let emb = vec![1.0 + pos, 0.0, 0.0, 0.0];
            let signal = detector.update(&emb, frame * 50_000).unwrap();
            if signal.detected {
                any_detected = true;
                assert!(signal.confidence > 0.0);
                assert!(signal.acceleration_magnitude > 0.0);
            }
        }
        assert!(any_detected, "가속되는 신호는 감지를 트리거해야 함");
    }

    #[test]
    fn test_constant_velocity_no_detection() {
        let config = make_config();
        let mut detector = IntentionDetector::new(config).unwrap();

        // 등속도 = 가속도 0 → 준비 움직임 없음
        for frame in 0..20_u64 {
            let pos = frame as f32 * 0.01; // 등속도
            let emb = vec![1.0 + pos, 0.0, 0.0, 0.0];
            let signal = detector.update(&emb, frame * 50_000).unwrap();
            assert!(
                !signal.detected,
                "등속도 움직임은 선행 신호를 유발해서는 안 됨"
            );
        }
    }
...
    #[test]
    fn test_embedding_diff() {
        let a = vec![2.0, 4.0];
        let b = vec![1.0, 2.0];
        let diff = embedding_diff(&a, &b, 0.5);
        assert!((diff[0] - 2.0).abs() < 1e-10); // (2-1)/0.5
        assert!((diff[1] - 4.0).abs() < 1e-10); // (4-2)/0.5
    }

    #[test]
    fn test_embedding_second_diff() {
        // 이차수열: 1, 4, 9 → 2차 차분 = 2
        let a = vec![9.0];
        let b = vec![4.0];
        let c = vec![1.0];
        let sd = embedding_second_diff(&a, &b, &c, 1.0);
        assert!((sd[0] - 2.0).abs() < 1e-10);
    }
}
