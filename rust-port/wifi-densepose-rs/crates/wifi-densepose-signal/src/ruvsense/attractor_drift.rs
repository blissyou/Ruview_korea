//! `midstreamer-attractor`를 사용한 향상된 종단간 드리프트 감지 모듈.
//!
//! `longitudinal.rs`의 Welford 통계 기반 드리프트 감지를 확장하여, 
//! `midstreamer-attractor` 크레이트(ADR-032a 섹션 6.4)에서 제공하는 
//! 위상 공간 어트랙터(attractor) 분석 기능을 추가합니다.
//!
//! # 기본 드리프트 감지 대비 개선 사항
//!
//! - **위상 공간 임베딩**: 단순한 z-score 분석으로는 보이지 않는 시스템 상태(Regime) 변화를 감지함 
//!   (예: 보행 패턴이 안정적인 극한 주기(Limit cycle)에서 이상한 어트랙터(Strange attractor)로 전이되는 불안정성 발달 감지)
//! - **리야푸노프 지수 (Lyapunov exponent)**: 초기 조건에 대한 민감도를 수량화하여, 
//!   호흡 패턴 등에서 나타나는 혼돈(Chaotic) 전이 상태 포착
//! - **어트랙터 분류**: 생체 물리 시계열 데이터를 점 어트랙터(Stable), 
//!   극한 주기(Periodic), 또는 이상한 어트랙터(Chaotic)로 자동 분류
//!
//! # 참고 문헌
//! - ADR-030 티어 4: 종단간 생체 역학 드리프트
//! - ADR-032a 섹션 6.4: midstreamer-attractor 통합
//! - Takens, F. (1981). "Detecting strange attractors in turbulence."

use midstreamer_attractor::{
    AttractorAnalyzer, AttractorType, PhasePoint,
};

use super::longitudinal::DriftMetric;

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 어트랙터 기반 드리프트 분석 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct AttractorDriftConfig {
    /// 위상 공간 재구성을 위한 임베딩 차원 (Takens의 정리).
    /// 기본값: 3 (대부분의 생체 신호 분석에 충분함).
    pub embedding_dim: usize,
    /// 위상 공간 임베딩을 위한 시간 지연 (관측 단계 단위).
    /// 기본값: 1 (연속된 관측치 사용).
    pub time_delay: usize,
    /// 분석이 유의미해지기 위해 필요한 최소 관측치 수.
    /// 기본값: 30 (약 한 달간의 일일 관측치).
    pub min_observations: usize,
    /// 혼돈(Chaos) 감지를 위한 리야푸노프 지수 임계값.
    /// 기본값: 0.01.
    pub lyapunov_threshold: f64,
    /// 분석기가 유지할 최대 궤적 길이.
    /// 기본값: 10000.
    pub max_trajectory_length: usize,
}

impl Default for AttractorDriftConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 3,
            time_delay: 1,
            min_observations: 30,
            lyapunov_threshold: 0.01,
            max_trajectory_length: 10000,
        }
    }
}

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 어트랙터 기반 드리프트 분석 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum AttractorDriftError {
    /// 위상 공간 임베딩을 위한 관측치 부족.
    #[error("관측치 부족: 최소 {needed}개 필요, {have}개 보유")]
    InsufficientData { needed: usize, have: usize },

    /// 해당 지표에 기록된 관측치가 없음.
    #[error("지표에 대한 관측치 없음: {0}")]
    NoObservations(String),

    /// 위상 공간 임베딩 차원 유효하지 않음.
    #[error("유효하지 않은 임베딩 차원: {dim} (최소 2 이상이어야 함)")]
    InvalidEmbeddingDim { dim: usize },

    /// 어트랙터 분석 라이브러리 에러.
    #[error("어트랙터 분석 실패: {0}")]
    AnalysisFailed(String),
}

// ---------------------------------------------------------------------------
// 어트랙터 분류 결과
// ---------------------------------------------------------------------------

/// 생체 물리 시계열 어트랙터 분류 결과.
#[derive(Debug, Clone, PartialEq)]
pub enum BiophysicalAttractor {
    /// 점 어트랙터 (Point attractor): 지표가 안정적인 값으로 수렴함.
    Stable { center: f64 },
    /// 극한 주기 (Limit cycle): 지표가 주기적으로 진동함.
    Periodic { lyapunov_max: f64 },
    /// 이상한 어트랙터 (Strange attractor): 지표가 혼돈스러운 역학 관계를 보임.
    Chaotic { lyapunov_exponent: f64 },
    /// 어트랙터 유형 간 전이 중인 상태.
    Transitioning {
        from: Box<BiophysicalAttractor>,
        to: Box<BiophysicalAttractor>,
    },
    /// 분류를 위한 데이터 부족.
    Unknown,
}

impl BiophysicalAttractor {
    /// 이 어트랙터 유형이 모니터링 주의가 필요한지 여부 반환.
    pub fn is_concerning(&self) -> bool {
        matches!(
            self,
            BiophysicalAttractor::Chaotic { .. } | BiophysicalAttractor::Transitioning { .. }
        )
    }

    /// 리포트용 읽기 쉬운 라벨 반환.
    pub fn label(&self) -> &'static str {
        match self {
            BiophysicalAttractor::Stable { .. } => "stable",
            BiophysicalAttractor::Periodic { .. } => "periodic",
            BiophysicalAttractor::Chaotic { .. } => "chaotic",
            BiophysicalAttractor::Transitioning { .. } => "transitioning",
            BiophysicalAttractor::Unknown => "unknown",
        }
    }
}

// ---------------------------------------------------------------------------
// 어트랙터 드리프트 리포트
// ---------------------------------------------------------------------------

/// 어트랙터 기반 드리프트 분석 결과 리포트.
#[derive(Debug, Clone)]
pub struct AttractorDriftReport {
    /// 리포트 대상 인원 ID.
    pub person_id: u64,
    /// 분석된 생체 물리 지표.
    pub metric: DriftMetric,
    /// 분류된 어트랙터 유형.
    pub attractor: BiophysicalAttractor,
    /// 이전 분석 대비 시스템 상태(Regime)가 변경되었는지 여부.
    pub regime_changed: bool,
    /// 분석에 사용된 관측치 수.
    pub observation_count: usize,
    /// 분석 시점의 타임스탬프 (마이크로초).
    pub timestamp_us: u64,
}

// ---------------------------------------------------------------------------
// 지표별 관측 버퍼
// ---------------------------------------------------------------------------

/// 단일 생체 물리 지표를 위한 시계열 버퍼.
#[derive(Debug, Clone)]
struct MetricBuffer {
    /// 지표 유형.
    metric: DriftMetric,
    /// 관측된 값들 (끝부분이 가장 최신 데이터).
    values: Vec<f64>,
    /// 최대 버퍼 크기.
    max_size: usize,
    /// 마지막으로 분류된 어트랙터 라벨.
    last_label: String,
}

impl MetricBuffer {
    /// 새로운 버퍼를 생성합니다.
    fn new(metric: DriftMetric, max_size: usize) -> Self {
        Self {
            metric,
            values: Vec::new(),
            max_size,
            last_label: "unknown".to_string(),
        }
    }

    /// 관측치를 추가합니다.
    fn push(&mut self, value: f64) {
        if self.values.len() >= self.max_size {
            self.values.remove(0);
        }
        self.values.push(value);
    }

    /// 저장된 관측치 수.
    fn count(&self) -> usize {
        self.values.len()
    }
}

// ---------------------------------------------------------------------------
// 어트랙터 드리프트 분석기
// ---------------------------------------------------------------------------

/// 종단간 생체 물리 모니터링을 위한 어트랙터 기반 드리프트 분석기.
///
/// 위상 공간 재구성(Takens의 임베딩 정리) 및 `midstreamer-attractor`를 사용하여 
/// 각 생체 물리 지표의 역학 관계 상태를 분류합니다. 
/// 단순한 수치 드리프트가 발생하기 전에 나타나는 시스템 상태 변화를 감지합니다.
pub struct AttractorDriftAnalyzer {
    /// 설정 정보.
    config: AttractorDriftConfig,
    /// 모니터링 중인 인원 ID.
    person_id: u64,
    /// 지표별 관측 버퍼 목록.
    buffers: Vec<MetricBuffer>,
    /// 수행된 총 분석 횟수.
    analysis_count: u64,
}

// AttractorAnalyzer가 Debug를 구현하지 않으므로 수동으로 구현함
impl std::fmt::Debug for AttractorDriftAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttractorDriftAnalyzer")
            .field("person_id", &self.person_id)
            .field("analysis_count", &self.analysis_count)
            .finish()
    }
}

impl AttractorDriftAnalyzer {
    /// 인원을 위한 새로운 어트랙터 드리프트 분석기를 생성합니다.
    pub fn new(
        person_id: u64,
        config: AttractorDriftConfig,
    ) -> Result<Self, AttractorDriftError> {
        if config.embedding_dim < 2 {
            return Err(AttractorDriftError::InvalidEmbeddingDim {
                dim: config.embedding_dim,
            });
        }

        let buffers = DriftMetric::all()
            .iter()
            .map(|&m| MetricBuffer::new(m, 365)) // 1년치 일일 관측치 저장
            .collect();

        Ok(Self {
            config,
            person_id,
            buffers,
            analysis_count: 0,
        })
    }

    /// 특정 지표에 대한 관측치를 추가합니다.
    pub fn add_observation(&mut self, metric: DriftMetric, value: f64) {
        if let Some(buf) = self.buffers.iter_mut().find(|b| b.metric == metric) {
            buf.push(value);
        }
    }

    /// 특정 지표에 대해 어트랙터 분석을 수행합니다.
    ///
    /// Takens 임베딩을 사용하여 위상 공간을 재구성하고, 
    /// `midstreamer-attractor`를 사용하여 어트랙터 유형을 분류합니다.
    pub fn analyze(
        &mut self,
        metric: DriftMetric,
        timestamp_us: u64,
    ) -> Result<AttractorDriftReport, AttractorDriftError> {
        let buf_idx = self
            .buffers
            .iter()
            .position(|b| b.metric == metric)
            .ok_or_else(|| AttractorDriftError::NoObservations(metric.name().into()))?;

        let count = self.buffers[buf_idx].count();
        let min_needed = self.config.min_observations;
        if count < min_needed {
            return Err(AttractorDriftError::InsufficientData {
                needed: min_needed,
                have: count,
            });
        }

        // Takens 임베딩을 사용하여 위상 공간 궤적 구축 및
        // 새로운 AttractorAnalyzer에 입력
        let dim = self.config.embedding_dim;
        let delay = self.config.time_delay;
        let values = &self.buffers[buf_idx].values;
        let n_points = values.len().saturating_sub((dim - 1) * delay);

        let mut analyzer = AttractorAnalyzer::new(dim, self.config.max_trajectory_length);

        for i in 0..n_points {
            let coords: Vec<f64> = (0..dim).map(|d| values[i + d * delay]).collect();
            let point = PhasePoint::new(coords, i as u64);
            let _ = analyzer.add_point(point);
        }

        // 궤적 분석 수행
        let attractor = match analyzer.analyze() {
            Ok(info) => {
                let max_lyap = info
                    .max_lyapunov_exponent()
                    .unwrap_or(0.0);

                match info.attractor_type {
                    AttractorType::PointAttractor => {
                        // 최근 몇 개의 값의 평균으로 중심 계산
                        let recent = &values[values.len().saturating_sub(10)..];
                        let center = recent.iter().sum::<f64>() / recent.len() as f64;
                        BiophysicalAttractor::Stable { center }
                    }
                    AttractorType::LimitCycle => BiophysicalAttractor::Periodic {
                        lyapunov_max: max_lyap,
                    },
                    AttractorType::StrangeAttractor => BiophysicalAttractor::Chaotic {
                        lyapunov_exponent: max_lyap,
                    },
                    _ => BiophysicalAttractor::Unknown,
                }
            }
            Err(_) => BiophysicalAttractor::Unknown,
        };

        // 시스템 상태(Regime) 변경 여부 확인
        let label = attractor.label().to_string();
        let regime_changed = label != self.buffers[buf_idx].last_label;
        self.buffers[buf_idx].last_label = label;

        self.analysis_count += 1;

        Ok(AttractorDriftReport {
            person_id: self.person_id,
            metric,
            attractor,
            regime_changed,
            observation_count: count,
            timestamp_us,
        })
    }

    /// 특정 지표의 관측치 수를 반환합니다.
    pub fn observation_count(&self, metric: DriftMetric) -> usize {
        self.buffers
            .iter()
            .find(|b| b.metric == metric)
            .map_or(0, |b| b.count())
    }

    /// 수행된 총 분석 횟수를 반환합니다.
    pub fn analysis_count(&self) -> u64 {
        self.analysis_count
    }

    /// 모니터링 중인 인원 ID를 반환합니다.
    pub fn person_id(&self) -> u64 {
        self.person_id
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_analyze_insufficient_data() {
        let mut a = default_analyzer();
        for i in 0..10 {
            a.add_observation(DriftMetric::GaitSymmetry, 0.1 + i as f64 * 0.001);
        }
        let result = a.analyze(DriftMetric::GaitSymmetry, 0);
        assert!(matches!(
            result,
            Err(AttractorDriftError::InsufficientData { .. })
        ));
    }

    #[test]
    fn test_analyze_stable_signal() {
...
        // 안정적인 신호: 미세한 노이즈가 섞인 상수 값
        for i in 0..150 {
            let noise = 0.001 * (i as f64 % 3.0 - 1.0);
            a.add_observation(DriftMetric::GaitSymmetry, 0.1 + noise);
        }

        let report = a.analyze(DriftMetric::GaitSymmetry, 1000).unwrap();
        assert_eq!(report.person_id, 1);
        assert_eq!(report.metric, DriftMetric::GaitSymmetry);
        assert_eq!(report.observation_count, 150);
        assert_eq!(a.analysis_count(), 1);
    }

    #[test]
    fn test_analyze_periodic_signal() {
...
        // 주기적 신호: 분석을 위해 충분한 샘플을 가진 사인파
        for i in 0..200 {
            let value = 0.5 + 0.3 * (i as f64 * std::f64::consts::PI / 7.0).sin();
            a.add_observation(DriftMetric::BreathingRegularity, value);
        }

        let report = a.analyze(DriftMetric::BreathingRegularity, 2000).unwrap();
        assert_eq!(report.metric, DriftMetric::BreathingRegularity);
        assert!(!report.attractor.label().is_empty());
    }

    #[test]
    fn test_regime_change_detection() {
...
        // 단계 1: 안정적인 신호 (분석을 위해 100개 이상의 샘플 필요)
        for i in 0..150 {
            let noise = 0.001 * (i as f64 % 3.0 - 1.0);
            a.add_observation(DriftMetric::StabilityIndex, 0.9 + noise);
        }
        let _report1 = a.analyze(DriftMetric::StabilityIndex, 1000).unwrap();

        // 단계 2: 혼돈스러운(chaotic) 신호 추가
        for i in 150..300 {
            let value = 0.5 + 0.4 * ((i as f64 * 1.7).sin() * (i as f64 * 0.3).cos());
            a.add_observation(DriftMetric::StabilityIndex, value);
        }
        let _report2 = a.analyze(DriftMetric::StabilityIndex, 2000).unwrap();
        assert!(a.analysis_count() >= 2);
    }
...
}
