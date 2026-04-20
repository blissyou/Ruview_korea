//! 강건한(robust) 이상치 감지 및 제거를 위한 Hampel 필터.
//!
//! 평균/표준편차 대신 이동 중앙값(running median)과 MAD(중앙값 절대 편차)를 사용합니다.
//! 이상치가 평균을 오염시켜 스스로를 숨기는 Z-score 방식과 달리, 
//! 최대 50%의 데이터 오염에도 견딜 수 있는 저항성을 가집니다.
//!
//! # 참고 문헌
//! - Hampel (1974), "The Influence Curve and its Role in Robust Estimation"
//! - WiGest (SenSys 2015), WiDance (MobiCom 2017)에서 사용됨

/// Hampel 필터 설정 구조체.
#[derive(Debug, Clone)]
pub struct HampelConfig {
    /// 반-윈도우 크기 (전체 윈도우 크기 = 2 * half_window + 1)
    pub half_window: usize,
    /// 추정된 σ 단위의 임계값 (일반적으로 3.0 사용)
    pub threshold: f64,
}

impl Default for HampelConfig {
    fn default() -> Self {
        Self {
            half_window: 3,
            threshold: 3.0,
        }
    }
}

/// Hampel 필터링 결과 구조체.
#[derive(Debug, Clone)]
pub struct HampelResult {
    /// 필터링된 신호 (이상치가 국소 중앙값으로 대체됨)
    pub filtered: Vec<f64>,
    /// 이상치가 감지된 인덱스 목록
    pub outlier_indices: Vec<usize>,
    /// 각 샘플에서의 국소 중앙값
    pub medians: Vec<f64>,
    /// 각 샘플에서 추정된 국소 σ 값
    pub sigma_estimates: Vec<f64>,
}

/// 가우시안 분포에서 MAD를 σ로 변환하기 위한 스케일 인자.
/// MAD = 0.6745 * σ → σ = MAD / 0.6745 = 1.4826 * MAD
const MAD_SCALE: f64 = 1.4826;

/// 1차원 신호에 Hampel 필터를 적용합니다.
///
/// 각 샘플에 대해 주변 윈도우의 중앙값과 MAD를 계산합니다.
/// 샘플이 중앙값으로부터 `threshold * σ_est` 이상 벗어나면
/// 해당 샘플을 중앙값으로 대체합니다.
pub fn hampel_filter(signal: &[f64], config: &HampelConfig) -> Result<HampelResult, HampelError> {
    if signal.is_empty() {
        return Err(HampelError::EmptySignal);
    }
    if config.half_window == 0 {
        return Err(HampelError::InvalidWindow);
    }

    let n = signal.len();
    let mut filtered = signal.to_vec();
    let mut outlier_indices = Vec::new();
    let mut medians = Vec::with_capacity(n);
    let mut sigma_estimates = Vec::with_capacity(n);

    for i in 0..n {
        let start = i.saturating_sub(config.half_window);
        let end = (i + config.half_window + 1).min(n);
        let window: Vec<f64> = signal[start..end].to_vec();

        let med = median(&window);
        let mad = median_absolute_deviation(&window, med);
        let sigma = MAD_SCALE * mad;

        medians.push(med);
        sigma_estimates.push(sigma);

        let deviation = (signal[i] - med).abs();
        let is_outlier = if sigma > 1e-15 {
            // 일반적인 경우: 편차를 임계값 * sigma와 비교
            deviation > config.threshold * sigma
        } else {
            // MAD가 0인 경우: 현재 샘플을 제외하고 윈도우 내 모든 값이 동일함.
            // 중앙값으로부터의 모든 0이 아닌 편차를 이상치로 간주함.
            deviation > 1e-15
        };

        if is_outlier {
            filtered[i] = med;
            outlier_indices.push(i);
        }
    }

    Ok(HampelResult {
        filtered,
        outlier_indices,
        medians,
        sigma_estimates,
    })
}

/// 2차원 배열의 각 행(예: 안테나별 CSI)에 Hampel 필터를 적용합니다.
pub fn hampel_filter_2d(
    data: &[Vec<f64>],
    config: &HampelConfig,
) -> Result<Vec<HampelResult>, HampelError> {
    data.iter().map(|row| hampel_filter(row, config)).collect()
}

/// 슬라이스의 중앙값을 계산합니다 (복사본을 정렬함).
fn median(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

/// 미리 계산된 중앙값을 사용하여 MAD(중앙값 절대 편차)를 계산합니다.
fn median_absolute_deviation(data: &[f64], med: f64) -> f64 {
    let deviations: Vec<f64> = data.iter().map(|x| (x - med).abs()).collect();
    median(&deviations)
}

/// Hampel 필터링 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum HampelError {
    #[error("신호가 비어있습니다")]
    EmptySignal,
    #[error("반-윈도우 크기는 0보다 커야 합니다")]
    InvalidWindow,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_signal_unchanged() {
        // 부드러운 사인파는 이상치가 없어야 함
        let signal: Vec<f64> = (0..100)
            .map(|i| (i as f64 * 0.1).sin())
            .collect();

        let result = hampel_filter(&signal, &HampelConfig::default()).unwrap();
        assert!(result.outlier_indices.is_empty());

        for i in 0..signal.len() {
            assert!(
                (result.filtered[i] - signal[i]).abs() < 1e-10,
                "인덱스 {}에서 깨끗한 신호가 수정됨",
                i
            );
        }
    }

    #[test]
    fn test_single_spike_detected() {
        let mut signal: Vec<f64> = vec![1.0; 50];
        signal[25] = 100.0; // 거대한 스파이크 발생

        let result = hampel_filter(&signal, &HampelConfig::default()).unwrap();
        assert!(result.outlier_indices.contains(&25));
        assert!((result.filtered[25] - 1.0).abs() < 1e-10); // 중앙값으로 대체됨
    }

    #[test]
    fn test_multiple_spikes() {
        let mut signal: Vec<f64> = (0..200)
            .map(|i| (i as f64 * 0.05).sin())
            .collect();

        // 스파이크 삽입
        signal[30] = 50.0;
        signal[100] = -50.0;
        signal[170] = 80.0;

        let config = HampelConfig {
            half_window: 5,
            threshold: 3.0,
        };
        let result = hampel_filter(&signal, &config).unwrap();

        assert!(result.outlier_indices.contains(&30));
        assert!(result.outlier_indices.contains(&100));
        assert!(result.outlier_indices.contains(&170));
    }

    #[test]
    fn test_z_score_masking_resistance() {
        // 50개의 깨끗한 샘플 + 많은 이상치: Z-score는 실패할 수 있지만, Hampel은 작동해야 함
        let mut signal: Vec<f64> = vec![0.0; 100];
        // 30% 오염 삽입 (Z-score는 혼란을 겪을 수준)
        for i in (0..100).step_by(3) {
            signal[i] = 50.0;
        }

        let config = HampelConfig {
            half_window: 5,
            threshold: 3.0,
        };
        let result = hampel_filter(&signal, &config).unwrap();

        // 오염된 샘플들이 이상치로 감지되어야 함
        assert!(!result.outlier_indices.is_empty());
    }

    #[test]
    fn test_2d_filtering() {
        let rows = vec![
            vec![1.0, 1.0, 100.0, 1.0, 1.0, 1.0, 1.0],
            vec![2.0, 2.0, 2.0, 2.0, -80.0, 2.0, 2.0],
        ];

        let results = hampel_filter_2d(&rows, &HampelConfig::default()).unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].outlier_indices.contains(&2));
        assert!(results[1].outlier_indices.contains(&4));
    }

    #[test]
    fn test_median_computation() {
        assert!((median(&[1.0, 3.0, 2.0]) - 2.0).abs() < 1e-10);
        assert!((median(&[1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-10);
        assert!((median(&[5.0]) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_empty_signal_error() {
        assert!(matches!(
            hampel_filter(&[], &HampelConfig::default()),
            Err(HampelError::EmptySignal)
        ));
    }
}
