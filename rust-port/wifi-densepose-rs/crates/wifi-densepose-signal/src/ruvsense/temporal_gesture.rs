//! `midstreamer-temporal-compare`를 사용한 향상된 제스처 분류 모듈.
//!
//! `gesture.rs`의 DTW 기반 제스처 분류기를 확장하여, 
//! `midstreamer-temporal-compare` 크레이트(ADR-032a 섹션 6.4)에서 제공하는 
//! 최적화된 시간적 비교 알고리즘을 사용합니다.
//!
//! # 기본 제스처 분류기 대비 개선 사항
//!
//! - **캐싱된 DTW**: 반복적인 비교를 위해 시퀀스 해시별로 결과를 캐싱함
//! - **다중 알고리즘**: DTW, LCS 및 편집 거리(Edit distance) 알고리즘 선택 가능
//! - **패턴 감지**: 하위 제스처 패턴 자동 추출 기능
//!
//! # 참고 문헌
//! - ADR-030 티어 6: 보이지 않는 상호작용 레이어 (Invisible Interaction Layer)
//! - ADR-032a 섹션 6.4: midstreamer-temporal-compare 통합

use midstreamer_temporal_compare::{
    ComparisonAlgorithm, Sequence, TemporalComparator,
};

use super::gesture::{GestureConfig, GestureError, GestureResult, GestureTemplate};

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 시간적 제스처 매칭을 위한 알고리즘 선택.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureAlgorithm {
    /// 동적 시간 워핑 (기본 제스처 모듈에서 사용되는 고전적 방식).
    Dtw,
    /// 최장 공통 부분 수열 (LCS, 드문드문 발생하는 제스처에 적합).
    Lcs,
    /// 편집 거리 (이산적인 제스처 단계 구분 시 적합).
    EditDistance,
}

impl GestureAlgorithm {
    /// midstreamer 비교 알고리즘 타입으로 변환합니다.
    pub fn to_comparison_algorithm(&self) -> ComparisonAlgorithm {
        match self {
            GestureAlgorithm::Dtw => ComparisonAlgorithm::DTW,
            GestureAlgorithm::Lcs => ComparisonAlgorithm::LCS,
            GestureAlgorithm::EditDistance => ComparisonAlgorithm::EditDistance,
        }
    }
}

/// 시간적 제스처 분류기 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct TemporalGestureConfig {
    /// 기본 제스처 설정 (특징 차원, 최소 시퀀스 길이 등).
    pub base: GestureConfig,
    /// 주 매칭 알고리즘.
    pub algorithm: GestureAlgorithm,
    /// 결과 캐싱 활성화 여부.
    pub enable_cache: bool,
    /// 캐시 용량 (저장할 비교 결과 수).
    pub cache_capacity: usize,
    /// 매칭을 위한 최대 거리 (낮을수록 엄격함).
    pub max_distance: f64,
    /// 비교기에서 허용하는 최대 시퀀스 길이.
    pub max_sequence_length: usize,
}

impl Default for TemporalGestureConfig {
    fn default() -> Self {
        Self {
            base: GestureConfig::default(),
            algorithm: GestureAlgorithm::Dtw,
            enable_cache: true,
            cache_capacity: 256,
            max_distance: 50.0,
            max_sequence_length: 1024,
        }
    }
}

// ---------------------------------------------------------------------------
// 시간적 제스처 분류기
// ---------------------------------------------------------------------------

/// `midstreamer-temporal-compare`를 사용하는 향상된 제스처 분류기.
///
/// 캐싱 기능이 포함된 다중 알고리즘 제스처 매칭을 제공합니다. 
/// 비교기는 `i64` 요소를 사용하며, 각 프레임은 스칼라 시간적 비교를 위해 
/// L2 노름(norm)으로 축소됩니다.
pub struct TemporalGestureClassifier {
    /// 설정 정보.
    config: TemporalGestureConfig,
    /// 등록된 제스처 템플릿들.
    templates: Vec<GestureTemplate>,
    /// midstreamer 형식으로 미리 변환된 템플릿 시퀀스들.
    template_sequences: Vec<Sequence<i64>>,
    /// 캐싱 기능이 포함된 시간적 비교기.
    comparator: TemporalComparator<i64>,
}

impl TemporalGestureClassifier {
    /// 새로운 시간적 제스처 분류기를 생성합니다.
    pub fn new(config: TemporalGestureConfig) -> Self {
        let comparator = TemporalComparator::new(
            config.cache_capacity,
            config.max_sequence_length,
        );
        Self {
            config,
            templates: Vec::new(),
            template_sequences: Vec::new(),
            comparator,
        }
    }

    /// 제스처 템플릿을 등록합니다.
    pub fn add_template(
        &mut self,
        template: GestureTemplate,
    ) -> Result<(), GestureError> {
        if template.name.is_empty() {
            return Err(GestureError::InvalidTemplateName(
                "템플릿 이름은 비어있을 수 없습니다".into(),
            ));
        }
        if template.feature_dim != self.config.base.feature_dim {
            return Err(GestureError::DimensionMismatch {
                expected: self.config.base.feature_dim,
                got: template.feature_dim,
            });
        }
        if template.sequence.len() < self.config.base.min_sequence_len {
            return Err(GestureError::SequenceTooShort {
                needed: self.config.base.min_sequence_len,
                got: template.sequence.len(),
            });
        }

        let seq = Self::to_sequence(&template.sequence);
        self.template_sequences.push(seq);
        self.templates.push(template);
        Ok(())
    }

    /// 등록된 템플릿 수를 반환합니다.
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// 등록된 템플릿들에 대해 섭동 시퀀스를 분류합니다.
    ///
    /// `midstreamer-temporal-compare`에서 제공하는 설정된 
    /// 비교 알고리즘(DTW, LCS 또는 편집 거리)을 사용합니다.
    pub fn classify(
        &self,
        sequence: &[Vec<f64>],
        person_id: u64,
        timestamp_us: u64,
    ) -> Result<GestureResult, GestureError> {
        if self.templates.is_empty() {
            return Err(GestureError::NoTemplates);
        }
        if sequence.len() < self.config.base.min_sequence_len {
            return Err(GestureError::SequenceTooShort {
                needed: self.config.base.min_sequence_len,
                got: sequence.len(),
            });
        }
        for frame in sequence {
            if frame.len() != self.config.base.feature_dim {
                return Err(GestureError::DimensionMismatch {
                    expected: self.config.base.feature_dim,
                    got: frame.len(),
                });
            }
        }

        let query_seq = Self::to_sequence(sequence);
        let algo = self.config.algorithm.to_comparison_algorithm();

        let mut best_distance = f64::INFINITY;
        let mut second_best = f64::INFINITY;
        let mut best_idx: Option<usize> = None;

        for (idx, template_seq) in self.template_sequences.iter().enumerate() {
            let result = self
                .comparator
                .compare(&query_seq, template_seq, algo);
            
            // ComparisonResult로부터 거리를 가져옴 (낮을수록 더 잘 매칭됨)
            let distance = match result {
                Ok(cr) => cr.distance,
                Err(_) => f64::INFINITY,
            };

            if distance < best_distance {
                second_best = best_distance;
                best_distance = distance;
                best_idx = Some(idx);
            } else if distance < second_best {
                second_best = distance;
            }
        }

        let recognized = best_distance <= self.config.max_distance;

        // 신뢰도: 1순위와 2순위 매칭 간의 차이를 기반으로 함
        let confidence = if recognized && second_best.is_finite() && second_best > 1e-10 {
            (1.0 - best_distance / second_best).clamp(0.0, 1.0)
        } else if recognized {
            (1.0 - best_distance / self.config.max_distance).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if let Some(idx) = best_idx {
            let template = &self.templates[idx];
            Ok(GestureResult {
                recognized,
                gesture_type: if recognized {
                    Some(template.gesture_type)
                } else {
                    None
                },
                template_name: if recognized {
                    Some(template.name.clone())
                } else {
                    None
                },
                distance: best_distance,
                confidence,
                person_id,
                timestamp_us,
            })
        } else {
            Ok(GestureResult {
                recognized: false,
                gesture_type: None,
                template_name: None,
                distance: f64::INFINITY,
                confidence: 0.0,
                person_id,
                timestamp_us,
            })
        }
    }

    /// 시간적 비교기로부터 캐시 통계 정보를 가져옵니다.
    pub fn cache_stats(&self) -> midstreamer_temporal_compare::CacheStats {
        self.comparator.cache_stats()
    }

    /// 현재 활성화된 비교 알고리즘을 반환합니다.
    pub fn algorithm(&self) -> GestureAlgorithm {
        self.config.algorithm
    }

    /// 특징 시퀀스를 midstreamer의 `Sequence<i64>` 형식으로 변환합니다.
    ///
    /// 제네릭 비교기에서 사용하기 위해 각 프레임의 L2 노름을 
    /// 1000을 곱해 i64 형식으로 양자화합니다.
    fn to_sequence(frames: &[Vec<f64>]) -> Sequence<i64> {
        let mut seq = Sequence::new();
        for (i, frame) in frames.iter().enumerate() {
            let norm = frame.iter().map(|x| x * x).sum::<f64>().sqrt();
            let quantized = (norm * 1000.0) as i64;
            seq.push(quantized, i as u64);
        }
        seq
    }
}

// TemporalComparator가 Debug를 구현하지 않으므로 수동으로 구현함
impl std::fmt::Debug for TemporalGestureClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TemporalGestureClassifier")
            .field("config", &self.config)
            .field("template_count", &self.templates.len())
            .finish()
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_temporal_classifier_creation() {
        let classifier = TemporalGestureClassifier::new(small_config());
        assert_eq!(classifier.template_count(), 0);
        assert_eq!(classifier.algorithm(), GestureAlgorithm::Dtw);
    }

    #[test]
    fn test_temporal_add_template() {
        let mut classifier = TemporalGestureClassifier::new(small_config());
        let template = make_template("wave", GestureType::Wave, 10, 4, wave_pattern);
        classifier.add_template(template).unwrap();
        assert_eq!(classifier.template_count(), 1);
    }
...
    #[test]
    fn test_temporal_classify_exact_match() {
        let mut classifier = TemporalGestureClassifier::new(small_config());
        let template = make_template("wave", GestureType::Wave, 10, 4, wave_pattern);
        classifier.add_template(template).unwrap();

        let seq: Vec<Vec<f64>> = (0..10)
            .map(|t| (0..4).map(|d| wave_pattern(t, d)).collect())
            .collect();

        let result = classifier.classify(&seq, 1, 100_000).unwrap();
        assert!(result.recognized, "정확한 매칭은 인식되어야 함");
        assert_eq!(result.gesture_type, Some(GestureType::Wave));
        assert!(result.distance < 1e-6, "정확한 매칭은 거리가 거의 0이어야 함");
    }
...
    #[test]
    fn test_to_sequence_conversion() {
        let frames: Vec<Vec<f64>> = vec![vec![3.0, 4.0], vec![0.0, 1.0]];
        let seq = TemporalGestureClassifier::to_sequence(&frames);
        // 첫 번째 요소: sqrt(9+16) = 5.0 -> 5000
        // 두 번째 요소: sqrt(0+1) = 1.0 -> 1000
        assert_eq!(seq.len(), 2);
    }
...
}
