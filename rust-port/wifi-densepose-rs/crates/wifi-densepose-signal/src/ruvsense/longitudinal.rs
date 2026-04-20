//! 종단간(Longitudinal) 생체 역학 드리프트 감지 모듈.
//!
//! Welford 온라인 통계를 사용하여 며칠/몇 주에 걸쳐 개인별 생체 물리적 베이스라인을 
//! 유지합니다. 보행 대칭성, 안정성, 호흡 규칙성, 미세 떨림 및 활동 수준의 
//! 유의미한 변화를 감지합니다. 저장된 임베딩 궤적과 연결된 
//! 추적 가능한 증거 리포트를 생성합니다.
//!
//! # 주요 불변 조건 (Key Invariants)
//! - 드리프트 감지가 활성화되려면 최소 7일 이상의 관측 데이터가 필요함
//! - 드리프트 경고는 2-sigma 이상의 편차가 최소 3일 연속 지속되어야 발생함
//! - 출력은 지표 값과 편차이며, 진단적 용어(의학적 용어)는 절대 사용하지 않음
//! - 수치적 안정성을 위해 Welford 통계는 윈도잉 없이 전체 이력을 사용함
//!
//! # 참고 문헌
//! - Welford, B.P. (1962). "Note on a Method for Calculating Corrected
//!   Sums of Squares." Technometrics.
//! - ADR-030 티어 4: 종단간 생체 역학 드리프트

use crate::ruvsense::field_model::WelfordStats;

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 종단간 모니터링 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum LongitudinalError {
    /// 드리프트 감지를 위한 관측 일수 부족.
    #[error("관측 일수 부족: 최소 {needed}일 필요, {got}일 보유")]
    InsufficientDays { needed: u32, got: u32 },

    /// 레지스트리에 해당 인원 ID가 없음.
    #[error("알 수 없는 인원 ID: {0}")]
    UnknownPerson(u64),

    /// 임베딩 차원 불일치.
    #[error("임베딩 차원 불일치: 예상치는 {expected}이나, {got} 보유")]
    EmbeddingDimensionMismatch { expected: usize, got: usize },

    /// 유효하지 않은 지표 값.
    #[error("{metric}에 대한 유효하지 않은 지표 값: {reason}")]
    InvalidMetric { metric: String, reason: String },
}

// ---------------------------------------------------------------------------
// 도메인 타입
// ---------------------------------------------------------------------------

/// 개인별로 추적되는 생체 물리적 지표 유형.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DriftMetric {
    /// 보행 대칭 비율 (0.0 = 완벽한 대칭, 높을수록 비대칭).
    GaitSymmetry,
    /// 안정성 지수 (낮을수록 덜 안정적임).
    StabilityIndex,
    /// 호흡 규칙성 (호흡 간격의 변동 계수).
    BreathingRegularity,
    /// 미세 떨림 진폭 (mm 단위, 고주파 포즈 지터로부터 계산).
    MicroTremor,
    /// 일일 활동 수준 (0-1 정규화된 값).
    ActivityLevel,
}

impl DriftMetric {
    /// 모든 지표 변체 목록 반환.
    pub fn all() -> &'static [DriftMetric] {
        &[
            DriftMetric::GaitSymmetry,
            DriftMetric::StabilityIndex,
            DriftMetric::BreathingRegularity,
            DriftMetric::MicroTremor,
            DriftMetric::ActivityLevel,
        ]
    }

    /// 읽기 쉬운 이름 반환.
    pub fn name(&self) -> &'static str {
        match self {
            DriftMetric::GaitSymmetry => "gait_symmetry",
            DriftMetric::StabilityIndex => "stability_index",
            DriftMetric::BreathingRegularity => "breathing_regularity",
            DriftMetric::MicroTremor => "micro_tremor",
            DriftMetric::ActivityLevel => "activity_level",
        }
    }
}

/// 드리프트 방향.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftDirection {
    /// 베이스라인 대비 지표가 증가함.
    Increasing,
    /// 베이스라인 대비 지표가 감소함.
    Decreasing,
}

/// 드리프트 리포트의 모니터링 수준.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MonitoringLevel {
    /// 레벨 1: 원시 생체 물리 지표 값.
    Physiological = 1,
    /// 레벨 2: 개인 베이스라인 편차 발생.
    Drift = 2,
    /// 레벨 3: 패턴 매칭된 위험 상관관계.
    RiskCorrelation = 3,
}

/// 추적 가능한 증거가 포함된 드리프트 리포트.
#[derive(Debug, Clone)]
pub struct DriftReport {
    /// 이 리포트가 해당하는 인원 ID.
    pub person_id: u64,
    /// 변화가 발생한 지표.
    pub metric: DriftMetric,
    /// 드리프트 방향.
    pub direction: DriftDirection,
    /// 개인 베이스라인 대비 z-score.
    pub z_score: f64,
    /// 현재 지표 값 (오늘 또는 가장 최근 데이터).
    pub current_value: f64,
    /// 이 지표의 베이스라인 평균.
    pub baseline_mean: f64,
    /// 베이스라인 표준편차.
    pub baseline_std: f64,
    /// 드리프트가 지속된 연속 일수.
    pub sustained_days: u32,
    /// 모니터링 수준.
    pub level: MonitoringLevel,
    /// 리포트가 생성된 마이크로초 단위 타임스탬프.
    pub timestamp_us: u64,
}

/// 한 인원에 대한 일일 지표 요약.
#[derive(Debug, Clone)]
pub struct DailyMetricSummary {
    /// 인원 ID.
    pub person_id: u64,
    /// 해당 날짜 타임스탬프 (날짜 시작 시점, 마이크로초).
    pub day_us: u64,
    /// 해당 날짜의 지표 값들.
    pub metrics: Vec<(DriftMetric, f64)>,
    /// 해당 날짜의 AETHER 임베딩 중심점.
    pub embedding_centroid: Option<Vec<f32>>,
}

// ---------------------------------------------------------------------------
// 개인 베이스라인
// ---------------------------------------------------------------------------

/// Welford 통계를 이용한 개인별 종단간 베이스라인 관리 구조체.
///
/// 인원의 전체 관측 이력 동안 각 생체 물리 지표에 대한 
/// 실행 평균 및 분산을 추적합니다. 수치적 안정성을 위해 
/// Welford 알고리즘을 사용합니다.
#[derive(Debug, Clone)]
pub struct PersonalBaseline {
    /// 고유 인원 식별자.
    pub person_id: u64,
    /// 지표별 Welford 누산기.
    pub gait_symmetry: WelfordStats,
    pub stability_index: WelfordStats,
    pub breathing_regularity: WelfordStats,
    pub micro_tremor: WelfordStats,
    pub activity_level: WelfordStats,
    /// AETHER 임베딩의 실행 중심점.
    pub embedding_centroid: Vec<f32>,
    /// 총 관측 일수.
    pub observation_days: u32,
    /// 마지막 업데이트 타임스탬프 (마이크로초).
    pub updated_at_us: u64,
    /// 지표별 연속 드리프트 일수 카운터.
    drift_counters: [u32; 5],
}

impl PersonalBaseline {
    /// 인원을 위한 새로운 베이스라인을 생성합니다.
    ///
    /// AETHER 임베딩의 경우 `embedding_dim`은 일반적으로 128입니다.
    pub fn new(person_id: u64, embedding_dim: usize) -> Self {
        Self {
            person_id,
            gait_symmetry: WelfordStats::new(),
            stability_index: WelfordStats::new(),
            breathing_regularity: WelfordStats::new(),
            micro_tremor: WelfordStats::new(),
            activity_level: WelfordStats::new(),
            embedding_centroid: vec![0.0; embedding_dim],
            observation_days: 0,
            updated_at_us: 0,
            drift_counters: [0; 5],
        }
    }

    /// 특정 지표에 대한 Welford 통계를 가져옵니다.
    pub fn stats_for(&self, metric: DriftMetric) -> &WelfordStats {
        match metric {
            DriftMetric::GaitSymmetry => &self.gait_symmetry,
            DriftMetric::StabilityIndex => &self.stability_index,
            DriftMetric::BreathingRegularity => &self.breathing_regularity,
            DriftMetric::MicroTremor => &self.micro_tremor,
            DriftMetric::ActivityLevel => &self.activity_level,
        }
    }

    /// 특정 지표에 대한 가변 Welford 통계를 가져옵니다.
    fn stats_for_mut(&mut self, metric: DriftMetric) -> &mut WelfordStats {
        match metric {
            DriftMetric::GaitSymmetry => &mut self.gait_symmetry,
            DriftMetric::StabilityIndex => &mut self.stability_index,
            DriftMetric::BreathingRegularity => &mut self.breathing_regularity,
            DriftMetric::MicroTremor => &mut self.micro_tremor,
            DriftMetric::ActivityLevel => &mut self.activity_level,
        }
    }

    /// drift_counters 배열에서의 지표 인덱스 반환.
    fn metric_index(metric: DriftMetric) -> usize {
        match metric {
            DriftMetric::GaitSymmetry => 0,
            DriftMetric::StabilityIndex => 1,
            DriftMetric::BreathingRegularity => 2,
            DriftMetric::MicroTremor => 3,
            DriftMetric::ActivityLevel => 4,
        }
    }

    /// 베이스라인이 드리프트 감지를 수행할 만큼 충분한 데이터를 가졌는지 여부 반환.
    pub fn is_ready(&self) -> bool {
        self.observation_days >= 7
    }

    /// 일일 요약 데이터를 사용하여 베이스라인을 업데이트합니다.
    ///
    /// 임계값을 초과하는 지표가 있을 경우 드리프트 리포트 목록을 반환합니다.
    pub fn update_daily(
        &mut self,
        summary: &DailyMetricSummary,
        timestamp_us: u64,
    ) -> Vec<DriftReport> {
        self.observation_days += 1;
        self.updated_at_us = timestamp_us;

        // EMA를 사용하여 임베딩 중심점 업데이트 (감쇄율 = 0.95)
        if let Some(ref emb) = summary.embedding_centroid {
            if emb.len() == self.embedding_centroid.len() {
                let alpha = 0.05_f32; // 1 - 0.95
                for (c, e) in self.embedding_centroid.iter_mut().zip(emb.iter()) {
                    *c = (1.0 - alpha) * *c + alpha * *e;
                }
            }
        }

        let mut reports = Vec::new();

        let observation_days = self.observation_days;

        for &(metric, value) in &summary.metrics {
            // 통계를 업데이트하고 가변 차용을 해제하기 전 필요한 값 추출
            let (z, baseline_mean, baseline_std) = {
                let stats = self.stats_for_mut(metric);
                stats.update(value);
                let z = stats.z_score(value);
                let mean = stats.mean;
                let std = stats.std_dev();
                (z, mean, std)
            };

            if !self.is_ready_at(observation_days) {
                continue;
            }

            let idx = Self::metric_index(metric);

            if z.abs() > 2.0 {
                self.drift_counters[idx] += 1;
            } else {
                self.drift_counters[idx] = 0;
            }

            if self.drift_counters[idx] >= 3 {
                let direction = if z > 0.0 {
                    DriftDirection::Increasing
                } else {
                    DriftDirection::Decreasing
                };

                let level = if self.drift_counters[idx] >= 7 {
                    MonitoringLevel::RiskCorrelation
                } else {
                    MonitoringLevel::Drift
                };

                reports.push(DriftReport {
                    person_id: self.person_id,
                    metric,
                    direction,
                    z_score: z,
                    current_value: value,
                    baseline_mean,
                    baseline_std,
                    sustained_days: self.drift_counters[idx],
                    level,
                    timestamp_us,
                });
            }
        }

        reports
    }

    /// 특정 관측 일수에서의 준비 상태 확인 (내부 헬퍼).
    fn is_ready_at(&self, days: u32) -> bool {
        days >= 7
    }

    /// 특정 지표의 현재 연속 드리프트 일수를 가져옵니다.
    pub fn drift_days(&self, metric: DriftMetric) -> u32 {
        self.drift_counters[Self::metric_index(metric)]
    }
}

// ---------------------------------------------------------------------------
// 임베딩 이력 (간소화된 HNSW 인덱싱 저장소)
// ---------------------------------------------------------------------------

/// 임베딩 이력 항목.
#[derive(Debug, Clone)]
pub struct EmbeddingEntry {
    /// 인원 ID.
    pub person_id: u64,
    /// 날짜 타임스탬프 (마이크로초).
    pub day_us: u64,
    /// AETHER 임베딩 벡터.
    pub embedding: Vec<f32>,
}

/// 종단간 추적을 위한 간소화된 임베딩 이력 저장소.
///
/// 실제 서비스에서는 빠른 최근접 이웃 탐색을 위해 HNSW 인덱스가 사용되겠지만, 
/// 이 구현에서는 정확성을 위해 무차별 대입(brute-force) 코사인 유사도를 사용합니다.
#[derive(Debug)]
pub struct EmbeddingHistory {
    entries: Vec<EmbeddingEntry>,
    max_entries: usize,
    embedding_dim: usize,
}

impl EmbeddingHistory {
    /// 새로운 임베딩 이력 저장소를 생성합니다.
    pub fn new(embedding_dim: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            embedding_dim,
        }
    }

    /// 임베딩 항목을 추가합니다.
    pub fn push(&mut self, entry: EmbeddingEntry) -> Result<(), LongitudinalError> {
        if entry.embedding.len() != self.embedding_dim {
            return Err(LongitudinalError::EmbeddingDimensionMismatch {
                expected: self.embedding_dim,
                got: entry.embedding.len(),
            });
        }
        if self.entries.len() >= self.max_entries {
            self.entries.drain(..1); // FIFO 방식 제거 — 일일 단위 삽입에 적합
        }
        self.entries.push(entry);
        Ok(())
    }

    /// 질의 벡터와 가장 유사한 K개의 임베딩을 찾습니다 (무차별 코사인 방식).
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut similarities: Vec<(usize, f32)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, cosine_similarity(query, &e.embedding)))
            .collect();

        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        similarities.truncate(k);
        similarities
    }

    /// 저장된 항목 수를 반환합니다.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 저장소가 비어있는지 여부를 반환합니다.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 인덱스로 항목을 가져옵니다.
    pub fn get(&self, index: usize) -> Option<&EmbeddingEntry> {
        self.entries.get(index)
    }

    /// 특정 인원에 대한 모든 항목을 가져옵니다.
    pub fn entries_for_person(&self, person_id: u64) -> Vec<&EmbeddingEntry> {
        self.entries
            .iter()
            .filter(|e| e.person_id == person_id)
            .collect()
    }
}

/// 두 f32 벡터 간의 코사인 유사도를 계산합니다.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    let denom = norm_a * norm_b;
    if denom < 1e-9 {
        0.0
    } else {
        dot / denom
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_baseline_not_ready_before_7_days() {
        let mut baseline = PersonalBaseline::new(1, 128);
        for day in 0..6 {
            let summary = make_daily_summary(1, day, [0.1, 0.9, 0.15, 0.5, 0.7]);
            let reports = baseline.update_daily(&summary, day * 86_400_000_000);
            assert!(reports.is_empty(), "7일 이전에는 드리프트가 감지되지 않아야 함");
        }
        assert!(!baseline.is_ready());
    }

    #[test]
    fn test_baseline_ready_after_7_days() {
        let mut baseline = PersonalBaseline::new(1, 128);
        for day in 0..7 {
            let summary = make_daily_summary(1, day, [0.1, 0.9, 0.15, 0.5, 0.7]);
            baseline.update_daily(&summary, day * 86_400_000_000);
        }
        assert!(baseline.is_ready());
        assert_eq!(baseline.observation_days, 7);
    }

    #[test]
    fn test_stable_metrics_no_drift() {
        let mut baseline = PersonalBaseline::new(1, 128);

        // 20일간의 안정적인 지표 데이터 입력
        for day in 0..20 {
            let summary = make_daily_summary(1, day, [0.1, 0.9, 0.15, 0.5, 0.7]);
            let reports = baseline.update_daily(&summary, day * 86_400_000_000);
            assert!(
                reports.is_empty(),
                "안정적인 지표는 드리프트를 발생시키지 않아야 함"
            );
        }
    }

    #[test]
    fn test_drift_detected_after_sustained_deviation() {
        let mut baseline = PersonalBaseline::new(1, 128);

        // 30일간 매우 안정적인 보행 대칭성(0.1) 데이터 입력
        for day in 0..30 {
            let noise = 0.001 * (day as f64 % 3.0 - 1.0); // 아주 작은 변화
            let summary = make_daily_summary(1, day, [0.1 + noise, 0.9, 0.15, 0.5, 0.7]);
            baseline.update_daily(&summary, day * 86_400_000_000);
        }

        // 이후 5일간 보행 대칭성에 거대한 드리프트(0.1 -> 5.0) 주입.
        // Welford가 이 값들을 누적하더라도, 30일간의 데이터가 평균을 0.1 근처에 고정하고 
        // 표준편차를 작게 유지하므로 z-score는 여전히 2.0을 훨씬 넘어야 함.
        let mut any_drift = false;
        for day in 30..36 {
            let summary = make_daily_summary(1, day, [5.0, 0.9, 0.15, 0.5, 0.7]);
            let reports = baseline.update_daily(&summary, day * 86_400_000_000);
            if !reports.is_empty() {
                any_drift = true;
                let r = &reports[0];
                assert_eq!(r.metric, DriftMetric::GaitSymmetry);
                assert_eq!(r.direction, DriftDirection::Increasing);
                assert!(r.z_score > 2.0);
                assert!(r.sustained_days >= 3);
            }
        }
        assert!(any_drift, "지속적인 편차 후 드리프트가 감지되어야 함");
    }

    #[test]
    fn test_drift_resolves_when_metric_returns() {
...
        // 3일간 드리프트 발생
        for day in 10..13 {
            let summary = make_daily_summary(1, day, [0.9, 0.9, 0.15, 0.5, 0.7]);
            baseline.update_daily(&summary, day * 86_400_000_000);
        }

        // 정상 상태로 복귀
        for day in 13..16 {
            let summary = make_daily_summary(1, day, [0.1, 0.9, 0.15, 0.5, 0.7]);
            let reports = baseline.update_daily(&summary, day * 86_400_000_000);
            // 정상 복귀 후 드리프트 카운터 초기화 확인
            if day == 15 {
                assert!(reports.is_empty(), "드리프트가 해제되어야 함");
                assert_eq!(baseline.drift_days(DriftMetric::GaitSymmetry), 0);
            }
        }
    }

    #[test]
    fn test_monitoring_level_escalation() {
...
        // 10일 이상 지속되는 거대한 드리프트는 RiskCorrelation으로 격상되어야 함.
        let mut max_level = MonitoringLevel::Physiological;
        for day in 30..42 {
            let summary = make_daily_summary(1, day, [10.0, 0.9, 0.15, 0.5, 0.7]);
            let reports = baseline.update_daily(&summary, day * 86_400_000_000);
            for r in &reports {
                if r.level > max_level {
                    max_level = r.level;
                }
            }
        }
        assert_eq!(
            max_level,
            MonitoringLevel::RiskCorrelation,
            "7일 이상 지속되는 드리프트는 RiskCorrelation 레벨에 도달해야 함"
        );
    }
...
}
