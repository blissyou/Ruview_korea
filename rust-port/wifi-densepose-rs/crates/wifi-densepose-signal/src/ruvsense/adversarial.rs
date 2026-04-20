//! 적대적 감지 (Adversarial detection): 물리적으로 불가능한 신호 식별 모듈.
//!
//! 다중 링크 일관성, 필드 모델 제약 조건 위반 여부, 그리고 물리적 타당성을 
//! 확인하여 위조되거나 주입된 WiFi 신호를 감지합니다. 단일 링크에 신호를 
//! 주입하는 방식으로는 멀티스테틱 메시를 속일 수 없는데, 이는 링크 간의 
//! 기하학적 제약 조건을 위반하게 되기 때문입니다.
//!
//! # 주요 검사 항목
//! 1. **다중 링크 일관성**: 실제 신체는 해당 위치를 가로지르는 모든 링크에 섭동을 일으킴. 
//!    신호 주입은 타겟이 된 소수의 링크에만 영향을 미침.
//! 2. **필드 모델 제약**: 섭동은 방의 고유 모드(eigenmode) 구조와 일치해야 함.
//! 3. **시간적 연속성**: 실제 움직임은 부드러움. 신호 주입은 임베딩 공간에서 불연속성을 유발함.
//! 4. **에너지 보존**: 모든 링크에 걸친 총 섭동 에너지는 존재하는 인원수 및 크기와 일치해야 함.
//!
//! # 참고 문헌
//! - ADR-030 티어 7: 적대적 감지

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 적대적 감지 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum AdversarialError {
    /// 다중 링크 일관성 검사를 위한 링크 수 부족.
    #[error("링크 부족: 최소 {needed}개 필요, {got}개 보유")]
    InsufficientLinks { needed: usize, got: usize },

    /// 차원 불일치.
    #[error("차원 불일치: 예상치는 {expected}이나, {got} 보유")]
    DimensionMismatch { expected: usize, got: usize },

    /// 제약 조건 검사를 위한 베이스라인 없음.
    #[error("베이스라인 없음 — 먼저 필드 모델을 캘리브레이션 하세요")]
    NoBaseline,
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 적대적 감지 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct AdversarialConfig {
    /// 메시 네트워크의 총 링크 수.
    pub n_links: usize,
    /// 다중 링크 일관성 검사를 위해 필요한 최소 링크 수 (기본값 4).
    pub min_links: usize,
    /// 일관성 임계값: 의견이 일치해야 하는 링크 비율 (0.0-1.0).
    pub consistency_threshold: f64,
    /// 단일 링크 에너지가 전체 에너지에서 차지할 수 있는 최대 비율.
    pub max_single_link_energy_ratio: f64,
    /// 임베딩 공간에서 허용되는 최대 시간적 불연속성 수치.
    pub max_temporal_discontinuity: f64,
    /// 인원당 허용되는 최대 섭동 에너지.
    pub max_energy_per_body: f64,
}

impl Default for AdversarialConfig {
    fn default() -> Self {
        Self {
            n_links: 12,
            min_links: 4,
            consistency_threshold: 0.6,
            max_single_link_energy_ratio: 0.5,
            max_temporal_discontinuity: 5.0,
            max_energy_per_body: 100.0,
        }
    }
}

// ---------------------------------------------------------------------------
// 감지 결과
// ---------------------------------------------------------------------------

/// 감지된 적대적 이상 징후 유형.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnomalyType {
    /// 단일 링크에서 다른 링크들과 일치하지 않는 섭동이 나타남 (신호 주입 의심).
    SingleLinkInjection,
    /// 섭동이 필드 모델의 고유 모드 구조를 위반함.
    FieldModelViolation,
    /// 임베딩 궤적에서 갑작스러운 불연속성 발생.
    TemporalDiscontinuity,
    /// 총 섭동 에너지가 추정된 인원수와 일치하지 않음.
    EnergyViolation,
    /// 여러 유형의 이상 징후가 동시에 감지됨.
    MultipleViolations,
}

impl AnomalyType {
    /// 읽기 쉬운 이름 반환.
    pub fn name(&self) -> &'static str {
        match self {
            AnomalyType::SingleLinkInjection => "single_link_injection",
            AnomalyType::FieldModelViolation => "field_model_violation",
            AnomalyType::TemporalDiscontinuity => "temporal_discontinuity",
            AnomalyType::EnergyViolation => "energy_violation",
            AnomalyType::MultipleViolations => "multiple_violations",
        }
    }
}

/// 단일 프레임에 대한 적대적 감지 결과.
#[derive(Debug, Clone)]
pub struct AdversarialResult {
    /// 이상 징후 감지 여부.
    pub anomaly_detected: bool,
    /// 감지된 이상 징후 유형.
    pub anomaly_type: Option<AnomalyType>,
    /// 이상 징후 점수 (0.0 = 깨끗함, 1.0 = 확실한 적대적 신호).
    pub anomaly_score: f64,
    /// 개별 검사 항목별 결과.
    pub checks: CheckResults,
    /// 영향을 받은 링크 인덱스 목록 (단일 링크 주입 시).
    pub affected_links: Vec<usize>,
    /// 마이크로초 단위 타임스탬프.
    pub timestamp_us: u64,
}

/// 개별 검사 항목 결과.
#[derive(Debug, Clone)]
pub struct CheckResults {
    /// 다중 링크 일관성 점수 (0.0 = 불일치, 1.0 = 완전 일치).
    pub consistency_score: f64,
    /// 필드 모델 잔차 점수 (낮을수록 고유 모드와 일치함).
    pub field_model_residual: f64,
    /// 시간적 연속성 점수 (낮을수록 부드러운 움직임임).
    pub temporal_continuity: f64,
    /// 에너지 보존 점수 (1.0에 가까울수록 일관됨).
    pub energy_ratio: f64,
}

// ---------------------------------------------------------------------------
// 적대적 감지기
// ---------------------------------------------------------------------------

/// 멀티스테틱 메시를 위한 적대적 신호 감지기.
///
/// 각 프레임에 대해 여러 독립적인 기준을 바탕으로 물리적 타당성을 검사합니다. 
/// 위조된 신호가 한두 개의 검사는 통과할 수 있어도, 모든 검사를 통과하기는 어렵습니다.
#[derive(Debug)]
pub struct AdversarialDetector {
    config: AdversarialConfig,
    /// 시간적 연속성 확인을 위한 이전 프레임의 링크별 에너지.
    prev_energies: Option<Vec<f64>>,
    /// 이전 프레임의 총 에너지.
    prev_total_energy: Option<f64>,
    /// 처리된 총 프레임 수.
    total_frames: u64,
    /// 감지된 총 이상 징후 수.
    anomaly_count: u64,
}

impl AdversarialDetector {
    /// 새로운 적대적 감지기를 생성합니다.
    pub fn new(config: AdversarialConfig) -> Result<Self, AdversarialError> {
        if config.n_links < config.min_links {
            return Err(AdversarialError::InsufficientLinks {
                needed: config.min_links,
                got: config.n_links,
            });
        }
        Ok(Self {
            config,
            prev_energies: None,
            prev_total_energy: None,
            total_frames: 0,
            anomaly_count: 0,
        })
    }

    /// 프레임의 적대적 이상 징후를 검사합니다.
    ///
    /// `link_energies`: 필드 모델로부터 얻은 링크별 섭동 에너지.
    /// `n_bodies`: 추정된 현재 인원수.
    /// `timestamp_us`: 프레임 타임스탬프.
    pub fn check(
        &mut self,
        link_energies: &[f64],
        n_bodies: usize,
        timestamp_us: u64,
    ) -> Result<AdversarialResult, AdversarialError> {
        if link_energies.len() != self.config.n_links {
            return Err(AdversarialError::DimensionMismatch {
                expected: self.config.n_links,
                got: link_energies.len(),
            });
        }

        self.total_frames += 1;

        let total_energy: f64 = link_energies.iter().sum();

        // 검사 1: 다중 링크 일관성
        let consistency = self.check_consistency(link_energies, total_energy);

        // 검사 2: 필드 모델 잔차 (간소화됨 — 에너지 분포 확인)
        let field_residual = self.check_field_model(link_energies, total_energy);

        // 검사 3: 시간적 연속성
        let temporal = self.check_temporal(link_energies, total_energy);

        // 검사 4: 에너지 보존
        let energy_ratio = self.check_energy(total_energy, n_bodies);

        // 다음 프레임을 위해 현재 데이터 저장
        self.prev_energies = Some(link_energies.to_vec());
        self.prev_total_energy = Some(total_energy);

        let checks = CheckResults {
            consistency_score: consistency,
            field_model_residual: field_residual,
            temporal_continuity: temporal,
            energy_ratio,
        };

        // 이상 징후 점수 집계
        let mut violations = Vec::new();

        if consistency < self.config.consistency_threshold {
            violations.push(AnomalyType::SingleLinkInjection);
        }
        if field_residual > 0.8 {
            violations.push(AnomalyType::FieldModelViolation);
        }
        if temporal > self.config.max_temporal_discontinuity {
            violations.push(AnomalyType::TemporalDiscontinuity);
        }
        if energy_ratio > 2.0 || (n_bodies > 0 && energy_ratio < 0.1) {
            violations.push(AnomalyType::EnergyViolation);
        }

        let anomaly_detected = !violations.is_empty();
        let anomaly_type = match violations.len() {
            0 => None,
            1 => Some(violations[0]),
            _ => Some(AnomalyType::MultipleViolations),
        };

        // 점수: 가중치 결합
        let anomaly_score = ((1.0 - consistency) * 0.4
            + field_residual * 0.2
            + (temporal / self.config.max_temporal_discontinuity).min(1.0) * 0.2
            + ((energy_ratio - 1.0).abs() / 2.0).min(1.0) * 0.2)
            .clamp(0.0, 1.0);

        // 영향받은 링크 찾기 (단일 링크 에너지 비율이 가장 높은 것들)
        let affected_links = if anomaly_detected {
            self.find_anomalous_links(link_energies, total_energy)
        } else {
            Vec::new()
        };

        if anomaly_detected {
            self.anomaly_count += 1;
        }

        Ok(AdversarialResult {
            anomaly_detected,
            anomaly_type,
            anomaly_score,
            checks,
            affected_links,
            timestamp_us,
        })
    }

    /// 다중 링크 일관성: 에너지 상관관계가 있는 링크의 비율은?
    ///
    /// 실제 신체는 많은 링크에 섭동을 일으키나, 신호 주입은 극소수에만 영향을 미침.
    fn check_consistency(&self, energies: &[f64], total: f64) -> f64 {
        if total < 1e-15 {
            return 1.0; // 섭동 없음 = 일관됨 (빈 방)
        }

        let mean = total / energies.len() as f64;
        let threshold = mean * 0.1; // 링크가 평균 에너지의 최소 10%를 가져야 함

        let active_count = energies.iter().filter(|&&e| e > threshold).count();
        active_count as f64 / energies.len() as f64
    }

    /// 필드 모델 확인: 에너지 분포가 물리적 전파 특성과 일치하는가?
    ///
    /// 실제 상황에서는 기하학적 배치에 따라 에너지가 여러 링크에 분산됨. 
    /// 집중된 신호 주입은 높은 잔차 점수를 받게 됨.
    fn check_field_model(&self, energies: &[f64], total: f64) -> f64 {
        if total < 1e-15 {
            return 0.0;
        }

        // 에너지 분포의 지니 계수(Gini coefficient) 계산
        // Gini = 0 → 완벽하게 균등함, Gini = 1 → 하나의 링크에 몰빵됨
        let n = energies.len() as f64;
        let mut sorted: Vec<f64> = energies.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let numerator: f64 = sorted
            .iter()
            .enumerate()
            .map(|(i, &x)| (2.0 * (i + 1) as f64 - n - 1.0) * x)
            .sum();

        let gini = numerator / (n * total);
        gini.clamp(0.0, 1.0)
    }

    /// 시간적 연속성: 이전 프레임 대비 링크별 에너지 변화량은?
    fn check_temporal(&self, energies: &[f64], _total: f64) -> f64 {
        match &self.prev_energies {
            None => 0.0, // 첫 프레임이므로 시간적 체크 건너뜀
            Some(prev) => {
                let diff_energy: f64 = energies
                    .iter()
                    .zip(prev.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                diff_energy
            }
        }
    }

    /// 에너지 보존: 총 에너지가 인원수와 일치하는가?
    fn check_energy(&self, total_energy: f64, n_bodies: usize) -> f64 {
        if n_bodies == 0 {
            // 사람이 없는데 발생하는 에너지는 의심스러움
            return if total_energy > 1e-10 {
                total_energy
            } else {
                0.0
            };
        }
        let expected = n_bodies as f64 * self.config.max_energy_per_body;
        if expected < 1e-15 {
            return 0.0;
        }
        total_energy / expected
    }

    /// 평균 대비 비정상적으로 높은 에너지를 가진 링크 식별.
    fn find_anomalous_links(&self, energies: &[f64], total: f64) -> Vec<usize> {
        if total < 1e-15 {
            return Vec::new();
        }

        energies
            .iter()
            .enumerate()
            .filter(|(_, &e)| e / total > self.config.max_single_link_energy_ratio)
            .map(|(i, _)| i)
            .collect()
    }

    /// 처리된 총 프레임 수 반환.
    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// 감지된 총 이상 징후 수 반환.
    pub fn anomaly_count(&self) -> u64 {
        self.anomaly_count
    }

    /// 이상 징후 발생률 (이상 징후 / 총 프레임).
    pub fn anomaly_rate(&self) -> f64 {
        if self.total_frames == 0 {
            0.0
        } else {
            self.anomaly_count as f64 / self.total_frames as f64
        }
    }

    /// 감지기 상태 초기화.
    pub fn reset(&mut self) {
        self.prev_energies = None;
        self.prev_total_energy = None;
        self.total_frames = 0;
        self.anomaly_count = 0;
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_clean_frame_no_anomaly() {
        let mut det = AdversarialDetector::new(default_config()).unwrap();

        // 모든 링크에 균등한 에너지 분포 (실제 인체 상황)
        let energies = vec![1.0, 1.1, 0.9, 1.0, 1.05, 0.95];
        let result = det.check(&energies, 1, 0).unwrap();

        assert!(
            !result.anomaly_detected,
            "균등한 에너지 분포는 이상 징후를 발생시키지 않아야 함"
        );
        assert!(result.anomaly_score < 0.5);
    }

    #[test]
    fn test_single_link_injection_detected() {
        let mut det = AdversarialDetector::new(default_config()).unwrap();

        // 하나의 링크에만 에너지가 집중됨 (신호 주입 상황)
        let energies = vec![10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let result = det.check(&energies, 0, 0).unwrap();

        assert!(
            result.anomaly_detected,
            "단일 링크 신호 주입은 감지되어야 함"
        );
        assert!(result.affected_links.contains(&0));
    }
...
    #[test]
    fn test_temporal_discontinuity() {
...
        // 프레임 1: 낮은 에너지
        let energies1 = vec![0.1; 6];
        det.check(&energies1, 0, 0).unwrap();

        // 프레임 2: 갑작스러운 거대 에너지 발생 (불연속성)
        let energies2 = vec![100.0; 6];
        let result = det.check(&energies2, 0, 50_000).unwrap();

        assert!(
            result.anomaly_detected,
            "시간적 불연속성이 감지되어야 함"
        );
    }

    #[test]
    fn test_energy_violation_too_high() {
        let mut det = AdversarialDetector::new(default_config()).unwrap();

        // 1명이 발생시킬 수 있는 기댓값보다 훨씬 큰 에너지
        let energies = vec![100.0; 6]; // 총 600, 명당 최대 10
        let result = det.check(&energies, 1, 0).unwrap();

        assert!(
            result.anomaly_detected,
            "과도한 에너지는 이상 징후를 트리거해야 함"
        );
    }
...
    #[test]
    fn test_gini_coefficient_uniform() {
        let det = AdversarialDetector::new(default_config()).unwrap();
        let energies = vec![1.0; 6];
        let total = 6.0;
        let gini = det.check_field_model(&energies, total);
        assert!(
            gini < 0.1,
            "균등한 분포는 낮은 지니 계수를 가져야 함: {}",
            gini
        );
    }

    #[test]
    fn test_gini_coefficient_concentrated() {
        let det = AdversarialDetector::new(default_config()).unwrap();
        let energies = vec![6.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let total = 6.0;
        let gini = det.check_field_model(&energies, total);
        assert!(
            gini > 0.5,
            "집중된 분포는 높은 지니 계수를 가져야 함: {}",
            gini
        );
    }
}
