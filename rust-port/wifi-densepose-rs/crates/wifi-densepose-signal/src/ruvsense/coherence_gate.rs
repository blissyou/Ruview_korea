//! 가간섭성 게이트 업데이트 정책 (Coherence-Gated Update Policy, ADR-029 섹션 2.6)
//!
//! 가간섭성(coherence) 점수에 임계값 기반의 게이팅 규칙을 적용하여, 
//! 후속 칼만 필터 업데이트를 제어하는 `GateDecision`을 생성합니다:
//!
//! - **수락 (Accept)** (가간섭성 > 0.85): 표준 노이즈 수준으로 전체 측정값 업데이트 수행.
//! - **예측 전용 (PredictOnly)** (0.5 < 가간섭성 < 0.85): 칼만 예측 단계만 수행, 
//!   측정 노이즈 가중치를 3배로 높여 적용.
//! - **거부 (Reject)** (가간섭성 < 0.5): 측정값을 완전히 버림.
//! - **재캘리브레이션 (Recalibrate)** (10초 이상 지속적으로 낮은 가간섭성): 
//!   SONA/AETHER 재캘리브레이션 파이프라인 트리거.
//!
//! 이 게이트는 `coherence` 모듈에서 생성된 가간섭성 점수와 
//! `CoherenceState`의 신선도(stale) 카운터를 기반으로 작동합니다.

/// 칼만 필터 업데이트 동작을 제어하는 게이트 결정(Gate decision).
#[derive(Debug, Clone, PartialEq)]
pub enum GateDecision {
    /// 가간섭성이 높음. 전체 칼만 측정값 업데이트를 진행함.
    /// 보정된 측정 노이즈 배수(1.0 = 표준)를 포함함.
    Accept {
        /// 측정 노이즈 배수 (완전 수락 시 1.0).
        noise_multiplier: f32,
    },

    /// 가간섭성이 보통임. 칼만 예측(predict) 단계만 실행함 (측정값 업데이트 없음).
    /// 사용될 경우 측정 노이즈는 3배로 팽창됨.
    PredictOnly,

    /// 가간섭성이 낮음. 이 측정값을 완전히 거부함.
    Reject,

    /// 장기간 낮은 가간섭성 지속. 환경 재캘리브레이션을 트리거함.
    /// 파이프라인은 마지막으로 확인된 양호한 포즈에서 출력을 고정하고 
    /// SONA/AETHER TTT(Test-Time Training) 적응 주기를 시작해야 함.
    Recalibrate {
        /// 낮은 가간섭성이 지속된 프레임 수.
        stale_frames: u64,
    },
}

impl GateDecision {
    /// 이 결정이 측정값 업데이트를 허용하는 경우 true를 반환함.
    pub fn allows_update(&self) -> bool {
        matches!(self, GateDecision::Accept { .. })
    }

    /// 이 결정이 거부 또는 재캘리브레이션인 경우 true를 반환함.
    pub fn is_rejected(&self) -> bool {
        matches!(self, GateDecision::Reject | GateDecision::Recalibrate { .. })
    }

    /// 수락된 결정에 대한 노이즈 배수를 반환하며, 그 외의 경우 None을 반환함.
    pub fn noise_multiplier(&self) -> Option<f32> {
        match self {
            GateDecision::Accept { noise_multiplier } => Some(*noise_multiplier),
            _ => None,
        }
    }
}

/// 게이트 정책 임계값 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct GatePolicyConfig {
    /// 측정값이 수락되는 가간섭성 임계값.
    pub accept_threshold: f32,
    /// 측정값이 거부되는 가간섭성 임계값.
    pub reject_threshold: f32,
    /// 재캘리브레이션을 트리거하기 전까지 허용되는 최대 신선도 상실 프레임 수.
    pub max_stale_frames: u64,
    /// PredictOnly 구역에서의 노이즈 팽창 계수.
    pub predict_only_noise: f32,
    /// 드리프트 프로필에 기반한 적응형 임계값 사용 여부.
    pub adaptive: bool,
}

impl Default for GatePolicyConfig {
    fn default() -> Self {
        Self {
            accept_threshold: 0.85,
            reject_threshold: 0.5,
            max_stale_frames: 200, // 20Hz 기준 10초
            predict_only_noise: 3.0,
            adaptive: false,
        }
    }
}

/// 가간섭성 점수를 게이트 결정으로 매핑하는 게이트 정책.
#[derive(Debug, Clone)]
pub struct GatePolicy {
    /// 수락 임계값.
    accept_threshold: f32,
    /// 거부 임계값.
    reject_threshold: f32,
    /// 재캘리브레이션 전 최대 신선도 상실 프레임 수.
    max_stale_frames: u64,
    /// 예측 전용 구역의 노이즈 팽창 계수.
    predict_only_noise: f32,
    /// 연속적으로 거부/예측전용 판정을 받은 프레임 수.
    consecutive_low: u64,
    /// 상태 전이 추적을 위한 마지막 결정 사항.
    last_decision: Option<GateDecision>,
}

impl GatePolicy {
    /// 주어진 임계값으로 게이트 정책을 생성함.
    pub fn new(accept: f32, reject: f32, max_stale: u64) -> Self {
        Self {
            accept_threshold: accept,
            reject_threshold: reject,
            max_stale_frames: max_stale,
            predict_only_noise: 3.0,
            consecutive_low: 0,
            last_decision: None,
        }
    }

    /// 설정을 바탕으로 게이트 정책을 생성함.
    pub fn from_config(config: &GatePolicyConfig) -> Self {
        Self {
            accept_threshold: config.accept_threshold,
            reject_threshold: config.reject_threshold,
            max_stale_frames: config.max_stale_frames,
            predict_only_noise: config.predict_only_noise,
            consecutive_low: 0,
            last_decision: None,
        }
    }

    /// 주어진 가간섭성 점수와 신선도 카운터에 대해 게이트 결정을 평가함.
    pub fn evaluate(&mut self, coherence_score: f32, stale_count: u64) -> GateDecision {
        let decision = if stale_count >= self.max_stale_frames {
            GateDecision::Recalibrate {
                stale_frames: stale_count,
            }
        } else if coherence_score >= self.accept_threshold {
            self.consecutive_low = 0;
            GateDecision::Accept {
                noise_multiplier: 1.0,
            }
        } else if coherence_score >= self.reject_threshold {
            self.consecutive_low += 1;
            GateDecision::PredictOnly
        } else {
            self.consecutive_low += 1;
            GateDecision::Reject
        };

        self.last_decision = Some(decision.clone());
        decision
    }

    /// 마지막 게이트 결정을 반환함 (있는 경우).
    pub fn last_decision(&self) -> Option<&GateDecision> {
        self.last_decision.as_ref()
    }

    /// 현재 연속된 낮은 가간섭성 프레임 수를 반환함.
    pub fn consecutive_low_count(&self) -> u64 {
        self.consecutive_low
    }

    /// 수락 임계값을 반환함.
    pub fn accept_threshold(&self) -> f32 {
        self.accept_threshold
    }

    /// 거부 임계값을 반환함.
    pub fn reject_threshold(&self) -> f32 {
        self.reject_threshold
    }

    /// 정책 상태를 초기화함 (예: 재캘리브레이션 후).
    pub fn reset(&mut self) {
        self.consecutive_low = 0;
        self.last_decision = None;
    }
}

impl Default for GatePolicy {
    fn default() -> Self {
        Self::from_config(&GatePolicyConfig::default())
    }
}

/// PredictOnly 구역을 위한 적응형 노이즈 배수를 계산함.
///
/// 가간섭성이 수락 임계값에서 거부 임계값으로 떨어짐에 따라, 
/// 노이즈 배수는 1.0에서 `max_inflation`까지 선형적으로 증가함.
pub fn adaptive_noise_multiplier(
    coherence: f32,
    accept: f32,
    reject: f32,
    max_inflation: f32,
) -> f32 {
    if coherence >= accept {
        return 1.0;
    }
    if coherence <= reject {
        return max_inflation;
    }
    let range = accept - reject;
    if range < 1e-6 {
        return max_inflation;
    }
    let t = (accept - coherence) / range;
    1.0 + t * (max_inflation - 1.0)
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn accept_high_coherence() {
        let mut gate = GatePolicy::new(0.85, 0.5, 200);
        let decision = gate.evaluate(0.95, 0);
        assert!(matches!(decision, GateDecision::Accept { noise_multiplier } if (noise_multiplier - 1.0).abs() < f32::EPSILON));
        assert!(decision.allows_update());
        assert!(!decision.is_rejected());
    }

    #[test]
    fn predict_only_moderate_coherence() {
        let mut gate = GatePolicy::new(0.85, 0.5, 200);
        let decision = gate.evaluate(0.7, 0);
        assert!(matches!(decision, GateDecision::PredictOnly));
        assert!(!decision.allows_update());
        assert!(!decision.is_rejected());
    }

    #[test]
    fn reject_low_coherence() {
        let mut gate = GatePolicy::new(0.85, 0.5, 200);
        let decision = gate.evaluate(0.3, 0);
        assert!(matches!(decision, GateDecision::Reject));
        assert!(!decision.allows_update());
        assert!(decision.is_rejected());
    }

    #[test]
    fn recalibrate_after_stale_timeout() {
        let mut gate = GatePolicy::new(0.85, 0.5, 200);
        let decision = gate.evaluate(0.3, 200);
        assert!(matches!(decision, GateDecision::Recalibrate { stale_frames: 200 }));
        assert!(decision.is_rejected());
    }
...
    #[test]
    fn consecutive_low_counter() {
        let mut gate = GatePolicy::new(0.85, 0.5, 200);
        gate.evaluate(0.3, 0);
        assert_eq!(gate.consecutive_low_count(), 1);
        gate.evaluate(0.6, 0);
        assert_eq!(gate.consecutive_low_count(), 2);
        gate.evaluate(0.9, 0); // 수락됨 -> 리셋
        assert_eq!(gate.consecutive_low_count(), 0);
    }
...
    #[test]
    fn adaptive_noise_midpoint() {
        let mid = adaptive_noise_multiplier(0.675, 0.85, 0.5, 3.0);
        assert!((mid - 2.0).abs() < 0.01, "중간 지점 노이즈는 약 2.0이어야 함, 실제값: {}", mid);
    }

    #[test]
    fn adaptive_noise_tiny_range() {
        // 수락 임계값과 거부 임계값이 같을 때, coherence >= 수락 이면 1.0 반환
        let val = adaptive_noise_multiplier(0.5, 0.5, 0.5, 3.0);
        assert!((val - 1.0).abs() < f32::EPSILON);
        // 두 임계값보다 낮으면 max_inflation 반환
        let val2 = adaptive_noise_multiplier(0.4, 0.5, 0.5, 3.0);
        assert!((val2 - 3.0).abs() < f32::EPSILON);
    }
...
}
