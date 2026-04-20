//! 개인별 CSI 섭동 패턴을 이용한 제스처 분류 모듈.
//!
//! DTW(Dynamic Time Warping) 알고리즘을 사용하여 개인별 CSI 섭동 시계열을 
//! 제스처 템플릿 라이브러리와 비교하여 제스처를 분류합니다. 시각적 특징이 아닌 
//! RF 섭동을 기반으로 작동하므로 벽 너머나 어두운 환경에서도 동작합니다.
//!
//! # 알고리즘
//! 1. 제스처 윈도우(~1초) 동안 개인별 CSI 섭동 데이터 수집
//! 2. 정규화 및 주성분 투영
//! 3. DTW 거리를 사용하여 저장된 제스처 템플릿과 비교
//! 4. 거리가 임계값보다 작은 가장 가까운 템플릿으로 분류
//!
//! # 지원되는 제스처
//! 손 흔들기(Wave), 가리키기(Point), 손짓하기(Beckon), 밀기(Push), 원 그리기(Circle), 
//! 그리고 사용자 정의 커스텀 템플릿.
//!
//! # 참고 문헌
//! - ADR-030 티어 6: 보이지 않는 상호작용 레이어 (Invisible Interaction Layer)
//! - Sakoe & Chiba (1978), "Dynamic programming algorithm optimization
//!   for spoken word recognition" IEEE TASSP

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 제스처 분류 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum GestureError {
    /// 제스처 시퀀스 길이가 너무 짧음.
    #[error("시퀀스가 너무 짧음: 최소 {needed} 프레임 필요, {got} 프레임 보유")]
    SequenceTooShort { needed: usize, got: usize },

    /// 분류를 위해 등록된 템플릿이 없음.
    #[error("등록된 제스처 템플릿이 없습니다")]
    NoTemplates,

    /// 특징 차원 불일치.
    #[error("특징 차원 불일치: 예상치는 {expected}이나, {got} 보유")]
    DimensionMismatch { expected: usize, got: usize },

    /// 유효하지 않은 템플릿 이름.
    #[error("유효하지 않은 템플릿 이름: {0}")]
    InvalidTemplateName(String),
}

// ---------------------------------------------------------------------------
// 도메인 타입
// ---------------------------------------------------------------------------

/// 내장 제스처 카테고리.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GestureType {
    /// 손 흔들기 (좌우 움직임).
    Wave,
    /// 대상을 가리키기.
    Point,
    /// 손짓하기 (이쪽으로 오라는 동작).
    Beckon,
    /// 앞으로 밀기 동작.
    Push,
    /// 원 그리기 동작.
    Circle,
    /// 사용자가 정의한 커스텀 제스처.
    Custom,
}

impl GestureType {
    /// 읽기 쉬운 이름 반환.
    pub fn name(&self) -> &'static str {
        match self {
            GestureType::Wave => "wave",
            GestureType::Point => "point",
            GestureType::Beckon => "beckon",
            GestureType::Push => "push",
            GestureType::Circle => "circle",
            GestureType::Custom => "custom",
        }
    }
}

/// 제스처 템플릿: 알려진 제스처에 대한 참조 시계열.
#[derive(Debug, Clone)]
pub struct GestureTemplate {
    /// 고유 템플릿 이름 (예: "wave_right", "push_forward").
    pub name: String,
    /// 제스처 카테고리.
    pub gesture_type: GestureType,
    /// 템플릿 특징 시퀀스: `[프레임 수][특징 차원]`.
    pub sequence: Vec<Vec<f64>>,
    /// 특징 차원.
    pub feature_dim: usize,
}

/// 제스처 분류 결과.
#[derive(Debug, Clone)]
pub struct GestureResult {
    /// 제스처가 인식되었는지 여부.
    pub recognized: bool,
    /// 인식된 경우의 제스처 유형.
    pub gesture_type: Option<GestureType>,
    /// 인식된 경우의 템플릿 이름.
    pub template_name: Option<String>,
    /// 최적 매칭된 템플릿과의 DTW 거리.
    pub distance: f64,
    /// 신뢰도 (0.0 ~ 1.0, 상대적 거리 기반).
    pub confidence: f64,
    /// 이 제스처를 수행한 인원 ID.
    pub person_id: u64,
    /// 마이크로초 단위 타임스탬프.
    pub timestamp_us: u64,
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 제스처 분류기 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct GestureConfig {
    /// 섭동 벡터의 특징 차원.
    pub feature_dim: usize,
    /// 유효한 제스처로 간주되기 위한 최소 시퀀스 길이 (프레임 단위).
    pub min_sequence_len: usize,
    /// 매칭을 위한 최대 DTW 거리 (낮을수록 더 엄격함).
    pub max_distance: f64,
    /// DTW Sakoe-Chiba 밴드 너비 (워핑 범위 제한).
    pub band_width: usize,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            feature_dim: 8,
            min_sequence_len: 10,
            max_distance: 50.0,
            band_width: 5,
        }
    }
}

// ---------------------------------------------------------------------------
// 제스처 분류기
// ---------------------------------------------------------------------------

/// DTW 템플릿 매칭을 사용하는 제스처 분류기.
///
/// 제스처 템플릿 라이브러리를 유지하고, 새로운 섭동 시퀀스에 대해 
/// 가장 가까운 템플릿을 찾아 분류합니다.
#[derive(Debug)]
pub struct GestureClassifier {
    config: GestureConfig,
    templates: Vec<GestureTemplate>,
}

impl GestureClassifier {
    /// 새로운 제스처 분류기를 생성합니다.
    pub fn new(config: GestureConfig) -> Self {
        Self {
            config,
            templates: Vec::new(),
        }
    }

    /// 제스처 템플릿을 등록합니다.
    pub fn add_template(&mut self, template: GestureTemplate) -> Result<(), GestureError> {
        if template.name.is_empty() {
            return Err(GestureError::InvalidTemplateName(
                "템플릿 이름은 비어있을 수 없습니다".into(),
            ));
        }
        if template.feature_dim != self.config.feature_dim {
            return Err(GestureError::DimensionMismatch {
                expected: self.config.feature_dim,
                got: template.feature_dim,
            });
        }
        if template.sequence.len() < self.config.min_sequence_len {
            return Err(GestureError::SequenceTooShort {
                needed: self.config.min_sequence_len,
                got: template.sequence.len(),
            });
        }
        self.templates.push(template);
        Ok(())
    }

    /// 등록된 템플릿 수를 반환합니다.
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// 등록된 템플릿들에 대해 섭동 시퀀스를 분류합니다.
    ///
    /// `sequence`는 섭동 특징들로 구성된 `[프레임 수][특징 차원]` 배열입니다.
    pub fn classify(
        &self,
        sequence: &[Vec<f64>],
        person_id: u64,
        timestamp_us: u64,
    ) -> Result<GestureResult, GestureError> {
        if self.templates.is_empty() {
            return Err(GestureError::NoTemplates);
        }
        if sequence.len() < self.config.min_sequence_len {
            return Err(GestureError::SequenceTooShort {
                needed: self.config.min_sequence_len,
                got: sequence.len(),
            });
        }
        // 특징 차원 검증
        for frame in sequence {
            if frame.len() != self.config.feature_dim {
                return Err(GestureError::DimensionMismatch {
                    expected: self.config.feature_dim,
                    got: frame.len(),
                });
            }
        }

        // 각 템플릿과의 DTW 거리 계산
        let mut best_dist = f64::INFINITY;
        let mut second_best_dist = f64::INFINITY;
        let mut best_idx: Option<usize> = None;

        for (idx, template) in self.templates.iter().enumerate() {
            let dist = dtw_distance(sequence, &template.sequence, self.config.band_width);
            if dist < best_dist {
                second_best_dist = best_dist;
                best_dist = dist;
                best_idx = Some(idx);
            } else if dist < second_best_dist {
                second_best_dist = dist;
            }
        }

        let recognized = best_dist <= self.config.max_distance;

        // 신뢰도: 1순위 매칭이 2순위보다 얼마나 더 뛰어난지 계산
        let confidence = if recognized && second_best_dist.is_finite() && second_best_dist > 1e-10 {
            (1.0 - best_dist / second_best_dist).clamp(0.0, 1.0)
        } else if recognized {
            (1.0 - best_dist / self.config.max_distance).clamp(0.0, 1.0)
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
                distance: best_dist,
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
}

// ---------------------------------------------------------------------------
// Dynamic Time Warping (DTW)
// ---------------------------------------------------------------------------

/// 두 다변량 시계열 간의 DTW 거리를 계산합니다.
///
/// 워핑(warping) 범위를 제한하기 위해 Sakoe-Chiba 밴드 제약 조건을 사용합니다. 
/// 각 프레임은 `feature_dim` 차원의 벡터입니다.
fn dtw_distance(seq_a: &[Vec<f64>], seq_b: &[Vec<f64>], band_width: usize) -> f64 {
    let n = seq_a.len();
    let m = seq_b.len();

    if n == 0 || m == 0 {
        return f64::INFINITY;
    }

    // 비용 행렬 (메모리 효율을 위해 2개의 행만 유지)
    let mut prev = vec![f64::INFINITY; m + 1];
    let mut curr = vec![f64::INFINITY; m + 1];
    prev[0] = 0.0;

    for i in 1..=n {
        curr[0] = f64::INFINITY;

        let j_start = if band_width >= i {
            1
        } else {
            i.saturating_sub(band_width).max(1)
        };
        let j_end = (i + band_width).min(m);

        for j in 1..=m {
            if j < j_start || j > j_end {
                curr[j] = f64::INFINITY;
                continue;
            }

            let cost = euclidean_distance(&seq_a[i - 1], &seq_b[j - 1]);
            curr[j] = cost
                + prev[j] // 삽입 (insertion)
                    .min(curr[j - 1]) // 삭제 (deletion)
                    .min(prev[j - 1]); // 매칭 (match)
        }

        std::mem::swap(&mut prev, &mut curr);
    }

    prev[m]
}

/// 두 특징 벡터 간의 유클리드 거리.
fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_add_template() {
        let mut classifier = GestureClassifier::new(small_config());
        let template = make_template("wave", GestureType::Wave, 10, 4, wave_pattern);
        classifier.add_template(template).unwrap();
        assert_eq!(classifier.template_count(), 1);
    }

    #[test]
    fn test_add_template_wrong_dim() {
        let mut classifier = GestureClassifier::new(small_config());
        let template = make_template("wave", GestureType::Wave, 10, 8, wave_pattern);
        assert!(matches!(
            classifier.add_template(template),
            Err(GestureError::DimensionMismatch { .. })
        ));
    }
...
    #[test]
    fn test_classify_exact_match() {
        let mut classifier = GestureClassifier::new(small_config());
        let template = make_template("wave", GestureType::Wave, 10, 4, wave_pattern);
        classifier.add_template(template).unwrap();

        // 정확히 동일한 패턴 입력
        let seq: Vec<Vec<f64>> = (0..10)
            .map(|t| (0..4).map(|d| wave_pattern(t, d)).collect())
            .collect();

        let result = classifier.classify(&seq, 1, 100_000).unwrap();
        assert!(result.recognized);
        assert_eq!(result.gesture_type, Some(GestureType::Wave));
        assert!(
            result.distance < 1e-10,
            "정확한 매칭은 거리가 0이어야 함"
        );
    }
...
    #[test]
    fn test_dtw_time_warped() {
        // 모양은 같으나 속도가 다른 두 시퀀스
        let a: Vec<Vec<f64>> = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let b: Vec<Vec<f64>> = vec![
            vec![0.0],
            vec![0.5],
            vec![1.0],
            vec![1.5],
            vec![2.0],
            vec![2.5],
            vec![3.0],
        ];
        let dist = dtw_distance(&a, &b, 4);
        // DTW는 길이가 달라도 시간 워핑을 통해 상대적으로 작은 거리를 반환해야 함
        assert!(dist < 2.0, "DTW는 시간 워핑을 처리해야 함, 실제값: {}", dist);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = vec![0.0, 3.0];
        let b = vec![4.0, 0.0];
        let d = euclidean_distance(&a, &b);
        assert!((d - 5.0).abs() < 1e-10);
    }
...
}
