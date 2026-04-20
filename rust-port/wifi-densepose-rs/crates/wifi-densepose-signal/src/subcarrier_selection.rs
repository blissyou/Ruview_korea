//! 서브캐리어 민감도 선택(Subcarrier Sensitivity Selection) 모듈
//!
//! 분산 비율(움직임 시 분산 / 정지 시 분산)을 사용하여 사람의 움직임에 대한 반응성을 기준으로 
//! 서브캐리어의 순위를 매기고, 가장 민감한 상위 K개를 선택합니다. 
//! 이를 통해 모든 서브캐리어를 사용할 때보다 SNR을 6-10 dB 향상시킬 수 있습니다.
//!
//! # 참고 문헌
//! - WiDance (MobiCom 2017)
//! - WiGest: 장치 없는 센싱을 위한 WiFi 제스처 활용 (SenSys 2015)

use ndarray::Array2;
use ruvector_mincut::MinCutBuilder;

/// 서브캐리어 선택 설정 구조체.
#[derive(Debug, Clone)]
pub struct SubcarrierSelectionConfig {
    /// 선택할 상위 서브캐리어의 수
    pub top_k: usize,
    /// 서브캐리어를 포함하기 위한 최소 민감도 비율
    pub min_sensitivity: f64,
}

impl Default for SubcarrierSelectionConfig {
    fn default() -> Self {
        Self {
            top_k: 20,
            min_sensitivity: 1.5,
        }
    }
}

/// 서브캐리어 선택 결과 구조체.
#[derive(Debug, Clone)]
pub struct SubcarrierSelection {
    /// 선택된 서브캐리어 인덱스 목록 (민감도 내림차순 정렬)
    pub selected_indices: Vec<usize>,
    /// 모든 서브캐리어에 대한 민감도 점수 (분산 비율)
    pub sensitivity_scores: Vec<f64>,
    /// 선택된 서브캐리어 열만 포함하는 필터링된 데이터 행렬
    pub selected_data: Option<Array2<f64>>,
}

/// 분산 비율을 사용하여 움직임에 가장 민감한 서브캐리어를 선택합니다.
///
/// `motion_data`: 움직임 발생 시의 (샘플 수 × 서브캐리어 수) CSI 진폭 데이터
/// `static_data`: 정지 상태일 때의 (샘플 수 × 서브캐리어 수) CSI 진폭 데이터
///
/// 민감도(Sensitivity) = var(motion[k]) / (var(static[k]) + ε)
pub fn select_sensitive_subcarriers(
    motion_data: &Array2<f64>,
    static_data: &Array2<f64>,
    config: &SubcarrierSelectionConfig,
) -> Result<SubcarrierSelection, SelectionError> {
    let (_, n_sc_motion) = motion_data.dim();
    let (_, n_sc_static) = static_data.dim();

    if n_sc_motion != n_sc_static {
        return Err(SelectionError::SubcarrierCountMismatch {
            motion: n_sc_motion,
            statik: n_sc_static,
        });
    }
    if n_sc_motion == 0 {
        return Err(SelectionError::NoSubcarriers);
    }

    let n_sc = n_sc_motion;
    let mut scores = Vec::with_capacity(n_sc);

    for k in 0..n_sc {
        let motion_var = column_variance(motion_data, k);
        let static_var = column_variance(static_data, k);
        let sensitivity = motion_var / (static_var + 1e-12);
        scores.push(sensitivity);
    }

    // 민감도 기준 내림차순 정렬
    let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // 최소 임계값 이상의 상위 K개 선택
    let selected: Vec<usize> = ranked
        .iter()
        .filter(|(_, score)| *score >= config.min_sensitivity)
        .take(config.top_k)
        .map(|(idx, _)| *idx)
        .collect();

    Ok(SubcarrierSelection {
        selected_indices: selected,
        sensitivity_scores: scores,
        selected_data: None,
    })
}

/// 시간 행렬로부터 민감한 서브캐리어의 데이터만 선택 및 추출합니다.
///
/// `data`: 필터링할 전체 (샘플 수 × 서브캐리어 수) CSI 행렬
/// `selection`: 이전에 계산된 서브캐리어 선택 정보
///
/// 선택된 열만 포함하는 새로운 행렬을 반환합니다.
pub fn extract_selected(
    data: &Array2<f64>,
    selection: &SubcarrierSelection,
) -> Result<Array2<f64>, SelectionError> {
    let (n_samples, n_sc) = data.dim();

    for &idx in &selection.selected_indices {
        if idx >= n_sc {
            return Err(SelectionError::IndexOutOfBounds { index: idx, max: n_sc });
        }
    }

    if selection.selected_indices.is_empty() {
        return Err(SelectionError::NoSubcarriersSelected);
    }

    let n_selected = selection.selected_indices.len();
    let mut result = Array2::zeros((n_samples, n_selected));

    for (col, &sc_idx) in selection.selected_indices.iter().enumerate() {
        for row in 0..n_samples {
            result[[row, col]] = data[[row, sc_idx]];
        }
    }

    Ok(result)
}

/// 분산만을 사용하는 온라인 서브캐리어 선택 (별도의 정지 상태 데이터 없음).
///
/// 절대 분산을 기준으로 순위를 매깁니다. 분산이 높은 서브캐리어는 
/// 환경 변화에 대한 더 많은 정보를 담고 있습니다.
pub fn select_by_variance(
    data: &Array2<f64>,
    config: &SubcarrierSelectionConfig,
) -> SubcarrierSelection {
    let (_, n_sc) = data.dim();
    let mut scores = Vec::with_capacity(n_sc);

    for k in 0..n_sc {
        scores.push(column_variance(data, k));
    }

    let mut ranked: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let selected: Vec<usize> = ranked
        .iter()
        .take(config.top_k)
        .map(|(idx, _)| *idx)
        .collect();

    SubcarrierSelection {
        selected_indices: selected,
        sensitivity_scores: scores,
        selected_data: None,
    }
}

/// 2D 배열의 단일 열에 대한 분산을 계산합니다.
fn column_variance(data: &Array2<f64>, col: usize) -> f64 {
    let n = data.nrows() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let col_data = data.column(col);
    let mean: f64 = col_data.sum() / n;
    col_data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

/// DynamicMinCut을 통해 서브캐리어를 (민감한, 둔감한) 그룹으로 분할합니다.
///
/// 유사도 그래프를 구축합니다: 서브캐리어는 정점이며, 간선은 분산 비율 거리의 역수를 
/// 인코딩합니다. Min-cut(최소 컷) 알고리즘은 상환(amortized) O(n^1.5 log n) 시간에 
/// 민감도가 높은 서브캐리어와 낮은 서브캐리어를 분리합니다.
///
/// # 인자
/// * `sensitivity` - 서브캐리어별 민감도 점수 (움직임 분산 / 정지 분산)
///
/// # 반환값
/// (민감한_인덱스, 둔감한_인덱스) — 입력 슬라이스에 대한 인덱스 목록
pub fn mincut_subcarrier_partition(sensitivity: &[f32]) -> (Vec<usize>, Vec<usize>) {
    let n = sensitivity.len();
    if n < 4 {
        // 의미 있는 컷을 만들기에는 너무 작음 — 모두 민감한 그룹으로 분류
        return ((0..n).collect(), Vec::new());
    }

    // 유사도 그래프 구축: 간선 가중치 = 1 / |sensitivity_i - sensitivity_j|
    // 가중치가 min_weight보다 큰 간선만 포함 (매우 약한 유사도는 제거)
    let min_weight = 0.5_f64;
    let mut edges: Vec<(u64, u64, f64)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (sensitivity[i] - sensitivity[j]).abs() as f64;
            let weight = if diff > 1e-9 { 1.0 / diff } else { 1e6_f64 };
            if weight > min_weight {
                edges.push((i as u64, j as u64, weight));
            }
        }
    }

    if edges.is_empty() {
        // 모든 서브캐리어의 민감도가 동일한 경우 — 중앙값을 기준으로 분할
        let median_idx = n / 2;
        return ((0..median_idx).collect(), (median_idx..n).collect());
    }

    let mc = MinCutBuilder::new()
        .exact()
        .with_edges(edges)
        .build()
        .expect("MinCutBuilder::build 실패");
    let (side_a, side_b) = mc.partition();

    // 평균 민감도가 더 높은 쪽을 "민감한" 그룹으로 설정
    let mean_a: f32 = if side_a.is_empty() {
        0.0_f32
    } else {
        side_a.iter().map(|&i| sensitivity[i as usize]).sum::<f32>() / side_a.len() as f32
    };
    let mean_b: f32 = if side_b.is_empty() {
        0.0_f32
    } else {
        side_b.iter().map(|&i| sensitivity[i as usize]).sum::<f32>() / side_b.len() as f32
    };

    if mean_a >= mean_b {
        (
            side_a.into_iter().map(|x| x as usize).collect(),
            side_b.into_iter().map(|x| x as usize).collect(),
        )
    } else {
        (
            side_b.into_iter().map(|x| x as usize).collect(),
            side_a.into_iter().map(|x| x as usize).collect(),
        )
    }
}

/// 서브캐리어 선택 과정에서 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum SelectionError {
    #[error("서브캐리어 수 불일치: 움직임 데이터={motion}, 정지 데이터={statik}")]
    SubcarrierCountMismatch { motion: usize, statik: usize },

    #[error("입력에 서브캐리어가 없습니다")]
    NoSubcarriers,

    #[error("선택 기준을 만족하는 서브캐리어가 없습니다")]
    NoSubcarriersSelected,

    #[error("서브캐리어 인덱스 {index}가 범위를 벗어남 (최대 {max})")]
    IndexOutOfBounds { index: usize, max: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sensitive_subcarriers_ranked() {
        // 3개의 서브캐리어: SC0는 높은 움직임 분산, SC1은 낮음, SC2는 중간
        let motion = Array2::from_shape_fn((100, 3), |(t, sc)| match sc {
            0 => (t as f64 * 0.1).sin() * 5.0,  // 높은 분산
            1 => (t as f64 * 0.1).sin() * 0.1,  // 낮은 분산
            2 => (t as f64 * 0.1).sin() * 2.0,  // 중간 분산
            _ => 0.0,
        });
        let statik = Array2::from_shape_fn((100, 3), |(_, _)| 0.01);

        let config = SubcarrierSelectionConfig {
            top_k: 3,
            min_sensitivity: 0.0,
        };
        let result = select_sensitive_subcarriers(&motion, &statik, &config).unwrap();

        // SC0가 1위여야 함 (가장 높은 민감도)
        assert_eq!(result.selected_indices[0], 0);
        // SC2가 2위
        assert_eq!(result.selected_indices[1], 2);
        // SC1이 마지막
        assert_eq!(result.selected_indices[2], 1);
    }

    #[test]
    fn test_top_k_limits_output() {
        let motion = Array2::from_shape_fn((50, 20), |(t, sc)| {
            (t as f64 * 0.05).sin() * (sc as f64 + 1.0)
        });
        let statik = Array2::from_elem((50, 20), 0.01);

        let config = SubcarrierSelectionConfig {
            top_k: 5,
            min_sensitivity: 0.0,
        };
        let result = select_sensitive_subcarriers(&motion, &statik, &config).unwrap();
        assert_eq!(result.selected_indices.len(), 5);
    }

    #[test]
    fn test_min_sensitivity_filter() {
        // 모든 서브캐리어의 민감도가 매우 낮음
        let motion = Array2::from_elem((50, 10), 1.0);
        let statik = Array2::from_elem((50, 10), 1.0);

        let config = SubcarrierSelectionConfig {
            top_k: 10,
            min_sensitivity: 2.0, // 아무도 통과 못함
        };
        let result = select_sensitive_subcarriers(&motion, &statik, &config).unwrap();
        assert!(result.selected_indices.is_empty());
    }

    #[test]
    fn test_extract_selected_columns() {
        let data = Array2::from_shape_fn((10, 5), |(r, c)| (r * 5 + c) as f64);

        let selection = SubcarrierSelection {
            selected_indices: vec![1, 3],
            sensitivity_scores: vec![0.0; 5],
            selected_data: None,
        };

        let extracted = extract_selected(&data, &selection).unwrap();
        assert_eq!(extracted.dim(), (10, 2));

        // 추출된 열 0은 원본의 열 1이어야 함
        for r in 0..10 {
            assert_eq!(extracted[[r, 0]], data[[r, 1]]);
            assert_eq!(extracted[[r, 1]], data[[r, 3]]);
        }
    }

    #[test]
    fn test_variance_based_selection() {
        let data = Array2::from_shape_fn((100, 5), |(t, sc)| {
            (t as f64 * 0.1).sin() * (sc as f64 + 1.0)
        });

        let config = SubcarrierSelectionConfig {
            top_k: 3,
            min_sensitivity: 0.0,
        };
        let result = select_by_variance(&data, &config);

        assert_eq!(result.selected_indices.len(), 3);
        // SC4(가장 큰 진폭)가 1위여야 함
        assert_eq!(result.selected_indices[0], 4);
    }

    #[test]
    fn test_mismatch_error() {
        let motion = Array2::zeros((10, 5));
        let statik = Array2::zeros((10, 3));

        assert!(matches!(
            select_sensitive_subcarriers(&motion, &statik, &SubcarrierSelectionConfig::default()),
            Err(SelectionError::SubcarrierCountMismatch { .. })
        ));
    }
}

#[cfg(test)]
mod mincut_tests {
    use super::*;

    #[test]
    fn mincut_partition_separates_high_low() {
        // 높은 민감도: 인덱스 0,1,2; 낮은 민감도: 3,4,5
        let sensitivity = vec![0.9_f32, 0.85, 0.92, 0.1, 0.12, 0.08];
        let (sensitive, insensitive) = mincut_subcarrier_partition(&sensitivity);
        // 높은 민감도 인덱스들이 함께 묶여야 함
        assert!(!sensitive.is_empty());
        assert!(!insensitive.is_empty());
        let sens_mean: f32 = sensitive.iter().map(|&i| sensitivity[i]).sum::<f32>() / sensitive.len() as f32;
        let insens_mean: f32 = insensitive.iter().map(|&i| sensitivity[i]).sum::<f32>() / insensitive.len() as f32;
        assert!(sens_mean > insens_mean, "sensitive 평균 {sens_mean}이 insensitive 평균 {insens_mean}보다 커야 함");
    }

    #[test]
    fn mincut_partition_small_input() {
        let sensitivity = vec![0.5_f32, 0.8];
        let (sensitive, insensitive) = mincut_subcarrier_partition(&sensitivity);
        assert_eq!(sensitive.len() + insensitive.len(), 2);
    }
}
