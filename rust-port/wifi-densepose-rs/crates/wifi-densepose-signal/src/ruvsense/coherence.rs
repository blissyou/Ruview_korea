//! 가간섭성(Coherence) 지표 계산 모듈 (ADR-029 섹션 2.5)
//!
//! 링크별 가간섭성은 현재의 CSI 관측값이 실행 중인 참조 템플릿과 
//! 얼마나 일치하는지를 정량화합니다. 이 지표는 서브캐리어별 
//! 가우시안 우도(likelihood)의 가중 평균으로 계산됩니다:
//!
//!   score = sum(w_i * exp(-0.5 * z_i^2)) / sum(w_i)
//!
//! 여기서 z_i = |current_i - reference_i| / sqrt(variance_i) 이고,
//! w_i = 1 / (variance_i + epsilon) 입니다.
//!
//! 분산이 낮은(안정적인) 서브캐리어가 점수를 지배하게 되어, 
//! 환경적 드리프트에는 민감하게 반응하면서도 신체 움직임에 의한 
//! 서브캐리어 변동은 허용합니다.
//!
//! # RuVector 통합
//!
//! CSI 신호를 환경적 드리프트와 신체 움직임 성분으로 분리하기 위해 
//! `ruvector-solver` 개념을 사용합니다.

/// 가간섭성 계산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum CoherenceError {
    /// 입력 벡터가 비어있음.
    #[error("가간섭성 계산을 위한 입력 데이터가 비어있습니다")]
    EmptyInput,

    /// 현재, 참조 및 분산 벡터 간의 길이 불일치.
    #[error("길이 불일치: 현재={current}, 참조={reference}, 분산={variance}")]
    LengthMismatch {
        current: usize,
        reference: usize,
        variance: usize,
    },

    /// 유효하지 않은 감쇄율 (0과 1 사이여야 함).
    #[error("유효하지 않은 EMA 감쇄율: {0} (0과 1 사이여야 함)")]
    InvalidDecay(f32),
}

/// 환경 변화에 따른 드리프트 프로필 분류.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftProfile {
    /// 환경이 안정적임 (유의미한 베이스라인 드리프트 없음).
    Stable,
    /// 느린 선형 드리프트 (온도, 습도 변화).
    Linear,
    /// 갑작스러운 단계적 변화 (문이 열림, 가구 이동).
    StepChange,
}

/// 가간섭성 상태를 관리하는 애그리게이트 루트(aggregate root).
///
/// 실행 중인 참조 템플릿(수락된 CSI 관측치의 지수 이동 평균)과 
/// 서브캐리어별 분산 추정치를 유지합니다.
#[derive(Debug, Clone)]
pub struct CoherenceState {
    /// 서브캐리어별 참조 진폭 (EMA).
    reference: Vec<f32>,
    /// 최근 윈도우에서의 서브캐리어별 분산.
    variance: Vec<f32>,
    /// 참조 업데이트를 위한 EMA 감쇄율 (기본값 0.95).
    decay: f32,
    /// 현재 가간섭성 점수 (0.0-1.0).
    current_score: f32,
    /// 마지막으로 수락된(일관된) 측정 이후 경과된 프레임 수.
    stale_count: u64,
    /// 현재 드리프트 프로필 분류.
    drift_profile: DriftProfile,
    /// 가간섭성 점수 수락 임계값.
    accept_threshold: f32,
    /// 참조 템플릿 초기화 여부.
    initialized: bool,
}

impl CoherenceState {
    /// 지정된 서브캐리어 수에 대한 새로운 가간섭성 상태를 생성합니다.
    pub fn new(n_subcarriers: usize, accept_threshold: f32) -> Self {
        Self {
            reference: vec![0.0; n_subcarriers],
            variance: vec![1.0; n_subcarriers],
            decay: 0.95,
            current_score: 1.0,
            stale_count: 0,
            drift_profile: DriftProfile::Stable,
            accept_threshold,
            initialized: false,
        }
    }

    /// 커스텀 EMA 감쇄율을 사용하여 생성합니다.
    pub fn with_decay(
        n_subcarriers: usize,
        accept_threshold: f32,
        decay: f32,
    ) -> std::result::Result<Self, CoherenceError> {
        if decay <= 0.0 || decay >= 1.0 {
            return Err(CoherenceError::InvalidDecay(decay));
        }
        let mut state = Self::new(n_subcarriers, accept_threshold);
        state.decay = decay;
        Ok(state)
    }

    /// 현재 가간섭성 점수를 반환합니다.
    pub fn score(&self) -> f32 {
        self.current_score
    }

    /// 마지막 수락된 측정 이후 경과된 프레임 수를 반환합니다.
    pub fn stale_count(&self) -> u64 {
        self.stale_count
    }

    /// 현재 드리프트 프로필을 반환합니다.
    pub fn drift_profile(&self) -> DriftProfile {
        self.drift_profile
    }

    /// 현재 참조 템플릿에 대한 참조를 반환합니다.
    pub fn reference(&self) -> &[f32] {
        &self.reference
    }

    /// 현재 분산 추정치에 대한 참조를 반환합니다.
    pub fn variance(&self) -> &[f32] {
        &self.variance
    }

    /// 참조 템플릿이 초기화되었는지 여부를 반환합니다.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// 캘리브레이션 관측치를 사용하여 참조를 초기화합니다.
    ///
    /// 센싱을 시작하기 전, 정적인 환경의 CSI 프레임을 사용하여 호출해야 합니다.
    pub fn initialize(&mut self, calibration: &[f32]) {
        self.reference = calibration.to_vec();
        self.variance = vec![1.0; calibration.len()];
        self.current_score = 1.0;
        self.stale_count = 0;
        self.initialized = true;
    }

    /// 새로운 관측치를 사용하여 가간섭성 상태를 업데이트합니다.
    ///
    /// 가간섭성 점수를 계산하고, 관측치가 수락된 경우 참조 템플릿을 
    /// 업데이트하며 데이터의 신선도(staleness)를 추적합니다.
    pub fn update(
        &mut self,
        current: &[f32],
    ) -> std::result::Result<f32, CoherenceError> {
        if current.is_empty() {
            return Err(CoherenceError::EmptyInput);
        }

        if !self.initialized {
            self.initialize(current);
            return Ok(1.0);
        }

        if current.len() != self.reference.len() {
            return Err(CoherenceError::LengthMismatch {
                current: current.len(),
                reference: self.reference.len(),
                variance: self.variance.len(),
            });
        }

        // 가간섭성 점수 계산
        let score = coherence_score(current, &self.reference, &self.variance);
        self.current_score = score;

        // 수락된 경우 참조 업데이트
        if score >= self.accept_threshold {
            self.update_reference(current);
            self.stale_count = 0;
        } else {
            self.stale_count += 1;
        }

        // 드리프트 프로필 업데이트
        self.drift_profile = classify_drift(score, self.stale_count);

        Ok(score)
    }

    /// EMA를 사용하여 참조 템플릿을 업데이트합니다.
    fn update_reference(&mut self, observation: &[f32]) {
        let alpha = 1.0 - self.decay;
        for i in 0..self.reference.len() {
            let old_ref = self.reference[i];
            self.reference[i] = self.decay * old_ref + alpha * observation[i];

            // Welford 스타일의 온라인 추정 방식으로 분산 업데이트
            let diff = observation[i] - old_ref;
            self.variance[i] = self.decay * self.variance[i] + alpha * diff * diff;
            // 분산이 0으로 수렴하지 않도록 보장
            if self.variance[i] < 1e-6 {
                self.variance[i] = 1e-6;
            }
        }
    }

    /// 신선도 카운터를 초기화합니다 (예: 재캘리브레이션 후).
    pub fn reset_stale(&mut self) {
        self.stale_count = 0;
    }
}

/// 현재 관측치와 참조 템플릿 간의 가간섭성 점수를 계산합니다.
///
/// 분산의 역수를 가중치로 사용하는 서브캐리어별 z-score를 사용합니다:
///
///   score = sum(w_i * exp(-0.5 * z_i^2)) / sum(w_i)
///
/// 여기서 z_i = |current_i - reference_i| / sqrt(variance_i) 이고,
/// w_i = 1 / (variance_i + epsilon) 입니다.
///
/// 완벽하게 일치할 때 1.0을 가지는 [0.0, 1.0] 범위의 값을 반환합니다.
pub fn coherence_score(
    current: &[f32],
    reference: &[f32],
    variance: &[f32],
) -> f32 {
    let n = current.len().min(reference.len()).min(variance.len());
    if n == 0 {
        return 0.0;
    }

    let epsilon = 1e-6_f32;
    let mut weighted_sum = 0.0_f32;
    let mut weight_sum = 0.0_f32;

    for i in 0..n {
        let var = variance[i].max(epsilon);
        let z = (current[i] - reference[i]).abs() / var.sqrt();
        let weight = 1.0 / (var + epsilon);
        let likelihood = (-0.5 * z * z).exp();
        weighted_sum += likelihood * weight;
        weight_sum += weight;
    }

    if weight_sum < epsilon {
        return 0.0;
    }

    (weighted_sum / weight_sum).clamp(0.0, 1.0)
}

/// 가간섭성 이력에 기반하여 드리프트 프로필을 분류합니다.
fn classify_drift(score: f32, stale_count: u64) -> DriftProfile {
    if score >= 0.85 {
        DriftProfile::Stable
    } else if stale_count < 10 {
        // 일시적인 가간섭성 상실 -> 단계적 변화 가능성 높음
        DriftProfile::StepChange
    } else {
        // 장기적인 낮은 가간섭성 -> 선형 드리프트
        DriftProfile::Linear
    }
}

/// 진단을 위해 서브캐리어별 z-score를 계산합니다.
///
/// 서브캐리어당 하나씩 z-score 벡터를 반환합니다.
pub fn per_subcarrier_zscores(
    current: &[f32],
    reference: &[f32],
    variance: &[f32],
) -> Vec<f32> {
    let n = current.len().min(reference.len()).min(variance.len());
    (0..n)
        .map(|i| {
            let var = variance[i].max(1e-6);
            (current[i] - reference[i]).abs() / var.sqrt()
        })
        .collect()
}

/// 이상치인 서브캐리어(임계값 이상의 z-score)를 식별합니다.
///
/// 이상치 서브캐리어의 인덱스 목록을 반환합니다.
pub fn outlier_subcarriers(
    current: &[f32],
    reference: &[f32],
    variance: &[f32],
    z_threshold: f32,
) -> Vec<usize> {
    let z_scores = per_subcarrier_zscores(current, reference, variance);
    z_scores
        .iter()
        .enumerate()
        .filter(|(_, &z)| z > z_threshold)
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn perfect_coherence() {
        let current = vec![1.0, 2.0, 3.0, 4.0];
        let reference = vec![1.0, 2.0, 3.0, 4.0];
        let variance = vec![0.01, 0.01, 0.01, 0.01];
        let score = coherence_score(&current, &reference, &variance);
        assert!((score - 1.0).abs() < 0.01, "완벽하게 일치할 경우 약 1.0이어야 함, 실제값: {}", score);
    }

    #[test]
    fn zero_coherence_large_deviation() {
        let current = vec![100.0, 200.0, 300.0];
        let reference = vec![0.0, 0.0, 0.0];
        let variance = vec![0.001, 0.001, 0.001];
        let score = coherence_score(&current, &reference, &variance);
        assert!(score < 0.01, "큰 편차가 있을 경우 약 0.0이어야 함, 실제값: {}", score);
    }
...
    #[test]
    fn state_update_accepted() {
        let mut state = CoherenceState::new(4, 0.5);
        state.initialize(&[1.0, 2.0, 3.0, 4.0]);
        let score = state.update(&[1.01, 2.01, 3.01, 4.01]).unwrap();
        assert!(score > 0.8, "작은 편차는 수락되어야 함, 실제값: {}", score);
        assert_eq!(state.stale_count(), 0);
    }
...
    #[test]
    fn drift_classification_stable() {
        assert_eq!(classify_drift(0.9, 0), DriftProfile::Stable);
    }

    #[test]
    fn drift_classification_step_change() {
        assert_eq!(classify_drift(0.3, 5), DriftProfile::StepChange);
    }

    #[test]
    fn drift_classification_linear() {
        assert_eq!(classify_drift(0.3, 20), DriftProfile::Linear);
    }
...
    #[test]
    fn coherence_score_with_high_variance() {
        let current = vec![5.0, 6.0, 7.0];
        let reference = vec![1.0, 2.0, 3.0];
        let variance = vec![100.0, 100.0, 100.0]; // 높은 분산
        let score = coherence_score(&current, &reference, &variance);
        // 분산이 높으면 편차가 상대적으로 작게 느껴짐
        assert!(score > 0.5, "높은 분산은 편차를 더 관대하게 수용해야 함, 실제값: {}", score);
    }
}
