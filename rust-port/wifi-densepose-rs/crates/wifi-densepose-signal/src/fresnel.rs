//! Fresnel 존 호흡 모델 (Fresnel Zone Breathing Model)
//!
//! 사람이 Fresnel 존 경계를 가로지를 때 발생하는 흉벽의 변위에 따른 
//! WiFi 신호 변화를 모델링합니다. 5 GHz (λ=60mm) 대역에서 호흡 시 
//! 발생하는 5-10mm의 흉벽 변위는 Fresnel 존 너비의 상당 부분을 차지하며, 
//! 이를 통해 측정 가능한 위상 및 진폭 변화를 만들어냅니다.
//!
//! # 참고 문헌
//! - FarSense: 센싱 거리 한계 극복 (MobiCom 2019)
//! - Wi-Sleep: 비접촉 수면 단계 측정 (UbiComp 2021)

use ruvector_solver::neumann::NeumannSolver;
use ruvector_solver::types::CsrMatrix;
use std::f64::consts::PI;

/// WiFi 센싱을 위한 물리 상수 및 기본값.
pub const SPEED_OF_LIGHT: f64 = 2.998e8; // 빛의 속도 (m/s)

/// TX-RX-신체 구성에 대한 Fresnel 존 기하학 구조체.
#[derive(Debug, Clone)]
pub struct FresnelGeometry {
    /// 송신점(TX)에서 신체 반사점까지의 거리 (미터)
    pub d_tx_body: f64,
    /// 신체 반사점에서 수신점(RX)까지의 거리 (미터)
    pub d_body_rx: f64,
    /// Hz 단위의 반송파 주파수 (예: 5.8 GHz의 경우 5.8e9)
    pub frequency: f64,
}

impl FresnelGeometry {
    /// 주어진 TX-신체-RX 구성에 대한 기하학 정보를 생성합니다.
    pub fn new(d_tx_body: f64, d_body_rx: f64, frequency: f64) -> Result<Self, FresnelError> {
        if d_tx_body <= 0.0 || d_body_rx <= 0.0 {
            return Err(FresnelError::InvalidDistance);
        }
        if frequency <= 0.0 {
            return Err(FresnelError::InvalidFrequency);
        }
        Ok(Self {
            d_tx_body,
            d_body_rx,
            frequency,
        })
    }

    /// 미터 단위의 파장.
    pub fn wavelength(&self) -> f64 {
        SPEED_OF_LIGHT / self.frequency
    }

    /// 신체 지점에서의 n번째 Fresnel 존 반경.
    ///
    /// F_n = sqrt(n * λ * d1 * d2 / (d1 + d2))
    pub fn fresnel_radius(&self, n: u32) -> f64 {
        let lambda = self.wavelength();
        let d1 = self.d_tx_body;
        let d2 = self.d_body_rx;
        (n as f64 * lambda * d1 * d2 / (d1 + d2)).sqrt()
    }

    /// 신체의 미세 변위 Δd (미터)에 의해 발생하는 위상 변화.
    ///
    /// 반사 경로는 왕복으로 인해 2*Δd만큼 변하며, 다음과 같은 위상 변화를 일으킵니다:
    /// ΔΦ = 2π * 2Δd / λ
    pub fn phase_change(&self, displacement_m: f64) -> f64 {
        2.0 * PI * 2.0 * displacement_m / self.wavelength()
    }

    /// 흉벽 변위로부터 예상되는 진폭 변화량.
    ///
    /// 반사 지점이 Fresnel 존 경계를 넘을 때 신호 진폭은 
    /// |sin(ΔΦ/2)|에 비례하여 변합니다.
    pub fn expected_amplitude_variation(&self, displacement_m: f64) -> f64 {
        let delta_phi = self.phase_change(displacement_m);
        (delta_phi / 2.0).sin().abs()
    }
}

/// Fresnel 존 모델을 사용한 호흡률 추정기.
#[derive(Debug, Clone)]
pub struct FresnelBreathingEstimator {
    geometry: FresnelGeometry,
    /// 호흡 시 예상되는 흉벽 변위 범위 (미터)
    min_displacement: f64,
    max_displacement: f64,
}

impl FresnelBreathingEstimator {
    /// 기하학 정보와 흉벽 변위 경계값을 사용하여 추정기를 생성합니다.
    ///
    /// 전형적인 성인의 흉벽 변위: 4-12mm (0.004-0.012 m)
    pub fn new(geometry: FresnelGeometry) -> Self {
        Self {
            geometry,
            min_displacement: 0.003,
            max_displacement: 0.015,
        }
    }

    /// 관측된 진폭 변화가 호흡 패턴과 일치하는지 확인합니다.
    ///
    /// 관측된 신호 변화가 호흡 범위 내의 흉벽 변위에 대해 
    /// 예상되는 Fresnel 모델 예측치와 일치하는지에 따라 
    /// 신뢰도(0.0-1.0)를 반환합니다.
    pub fn breathing_confidence(&self, observed_amplitude_variation: f64) -> f64 {
        let min_expected = self.geometry.expected_amplitude_variation(self.min_displacement);
        let max_expected = self.geometry.expected_amplitude_variation(self.max_displacement);

        let (low, high) = if min_expected < max_expected {
            (min_expected, max_expected)
        } else {
            (max_expected, min_expected)
        };

        if observed_amplitude_variation >= low && observed_amplitude_variation <= high {
            // 예상 범위 내: 높은 신뢰도
            1.0
        } else if observed_amplitude_variation < low {
            // 범위 미달: 선형적으로 스케일링
            (observed_amplitude_variation / low).clamp(0.0, 1.0)
        } else {
            // 범위 초과: 더 큰 움직임(걷기 등)일 수 있음, 호흡에 대한 신뢰도 낮춤
            (high / observed_amplitude_variation).clamp(0.0, 1.0)
        }
    }

    /// Fresnel 모델을 사용하여 시간적 진폭 신호로부터 호흡률을 추정합니다.
    ///
    /// 자기상관(Autocorrelation)을 통해 주기성을 찾고, 예상되는 
    /// Fresnel 진폭 범위와 비교하여 검증합니다. (rate_bpm, confidence)를 반환합니다.
    pub fn estimate_breathing_rate(
        &self,
        amplitude_signal: &[f64],
        sample_rate: f64,
    ) -> Result<BreathingEstimate, FresnelError> {
        if amplitude_signal.len() < 10 {
            return Err(FresnelError::InsufficientData {
                needed: 10,
                got: amplitude_signal.len(),
            });
        }
        if sample_rate <= 0.0 {
            return Err(FresnelError::InvalidFrequency);
        }

        // DC 성분 제거 (평균 제거)
        let mean: f64 = amplitude_signal.iter().sum::<f64>() / amplitude_signal.len() as f64;
        let centered: Vec<f64> = amplitude_signal.iter().map(|x| x - mean).collect();

        // 주기성을 찾기 위한 자기상관 수행
        let n = centered.len();
        let max_lag = (sample_rate * 10.0) as usize; // 최대 10초 (6 BPM)
        let min_lag = (sample_rate * 1.5) as usize; // 최소 1.5초 (40 BPM)
        let max_lag = max_lag.min(n / 2);

        if min_lag >= max_lag {
            return Err(FresnelError::InsufficientData {
                needed: (min_lag * 2 + 1),
                got: n,
            });
        }

        // 호흡 범위의 시차(lag)에 대해 자기상관 계산
        let mut best_lag = min_lag;
        let mut best_corr = f64::NEG_INFINITY;
        let norm: f64 = centered.iter().map(|x| x * x).sum();

        if norm < 1e-15 {
            return Err(FresnelError::NoSignal);
        }

        for lag in min_lag..max_lag {
            let mut corr = 0.0;
            for i in 0..(n - lag) {
                corr += centered[i] * centered[i + lag];
            }
            corr /= norm;

            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }

        let period_seconds = best_lag as f64 / sample_rate;
        let rate_bpm = 60.0 / period_seconds;

        // Fresnel 신뢰도를 위해 진폭 변화량 계산
        let amp_var = amplitude_variation(&centered);
        let fresnel_conf = self.breathing_confidence(amp_var);

        // 자기상관 품질 (0.3 이상이면 양호한 주기성)
        let autocorr_conf = best_corr.max(0.0).min(1.0);

        let confidence = fresnel_conf * 0.4 + autocorr_conf * 0.6;

        Ok(BreathingEstimate {
            rate_bpm,
            confidence,
            period_seconds,
            autocorrelation_peak: best_corr,
            fresnel_confidence: fresnel_conf,
            amplitude_variation: amp_var,
        })
    }
}

/// 호흡률 추정 결과 구조체.
#[derive(Debug, Clone)]
pub struct BreathingEstimate {
    /// 분당 호흡수(BPM) 단위의 추정된 호흡률
    pub rate_bpm: f64,
    /// 결합된 신뢰도 (0.0-1.0)
    pub confidence: f64,
    /// 초 단위의 추정된 호흡 주기
    pub period_seconds: f64,
    /// 감지된 주기에서의 피크 자기상관 값
    pub autocorrelation_peak: f64,
    /// Fresnel 모델 일치 여부에 따른 신뢰도
    pub fresnel_confidence: f64,
    /// 관측된 진폭 변화량
    pub amplitude_variation: f64,
}

/// 피크-투-피크(peak-to-peak) 진폭 변화량을 계산합니다 (정규화됨).
fn amplitude_variation(signal: &[f64]) -> f64 {
    if signal.is_empty() {
        return 0.0;
    }
    let max = signal.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = signal.iter().cloned().fold(f64::INFINITY, f64::min);
    max - min
}

/// 다중 서브캐리어 Fresnel 관측치로부터 TX-신체 및 신체-RX 거리를 추정합니다.
///
/// 정확한 기하학적 배치를 모를 때, 여러 서브캐리어 파장은 동일한 흉벽 변위에 대해 
/// 서로 다른 Fresnel 존 횡단을 제공합니다. 이 함수는 결과적으로 발생하는 과결정계(over-determined system)를 
/// 풀어 d1 (TX→신체) 및 d2 (신체→RX) 거리를 추정합니다.
///
/// # 인자
/// * `observations` - 서로 다른 서브캐리어로부터 얻은 (파장_미터, 관측된_진폭_변화) 쌍의 벡터
/// * `d_total` - 알려진 TX-RX 간의 직선 거리 (미터)
///
/// # 반환값
/// 3개 이상의 관측치로 계산 가능한 경우 Some((d1, d2)), 그렇지 않으면 None
pub fn solve_fresnel_geometry(
    observations: &[(f32, f32)],
    d_total: f32,
) -> Option<(f32, f32)> {
    let n = observations.len();
    if n < 3 {
        return None;
    }

    // 파장별 계수 수집
    let inv_w_sq_sum: f32 = observations.iter().map(|(w, _)| 1.0 / (w * w)).sum();
    let a_over_w_sum: f32 = observations.iter().map(|(w, a)| a / w).sum();

    // 상대적 Tikhonov 정규화 λ=0.5*inv_w_sq_sum을 적용하여 [d1, d2]^T에 대한 정규 방정식을 풉니다.
    // 상대적 스케일링은 Jacobi 반복 행렬의 스펙트럼 반경이 NeumannSolver에서 요구하는 
    // 수렴 경계 내인 ~0.667이 되도록 보장합니다.
    // (A^T A + λI) x = A^T b
    // 선형화된 시스템: coefficient[0] = 1/w, coefficient[1] = -1/w
    // 따라서 A^T A = [[inv_w_sq_sum, -inv_w_sq_sum], [-inv_w_sq_sum, inv_w_sq_sum]] + λI
    let lambda = 0.5 * inv_w_sq_sum;
    let a00 = inv_w_sq_sum + lambda;
    let a11 = inv_w_sq_sum + lambda;
    let a01 = -inv_w_sq_sum;

    let ata = CsrMatrix::<f32>::from_coo(
        2,
        2,
        vec![(0, 0, a00), (0, 1, a01), (1, 0, a01), (1, 1, a11)],
    );
    let atb = vec![a_over_w_sum, -a_over_w_sum];

    let solver = NeumannSolver::new(1e-5, 300);
    match solver.solve(&ata, &atb) {
        Ok(result) => {
            let d1 = result.solution[0].abs().clamp(0.1, d_total - 0.1);
            let d2 = (d_total - d1).clamp(0.1, d_total - 0.1);
            Some((d1, d2))
        }
        Err(_) => None,
    }
}

#[cfg(test)]
mod solver_fresnel_tests {
    use super::*;

    #[test]
    fn fresnel_geometry_insufficient_obs() {
        // 관측치 3개 미만 → None
        let obs = vec![(0.06_f32, 0.5_f32), (0.05, 0.4)];
        assert!(solve_fresnel_geometry(&obs, 5.0).is_none());
    }

    #[test]
    fn fresnel_geometry_returns_valid_distances() {
        let obs = vec![
            (0.06_f32, 0.3_f32),
            (0.055, 0.25),
            (0.05, 0.35),
            (0.045, 0.2),
        ];
        let result = solve_fresnel_geometry(&obs, 5.0);
        assert!(result.is_some(), "4개의 관측치로 풀 수 있어야 함");
        let (d1, d2) = result.unwrap();
        assert!(d1 > 0.0 && d1 < 5.0, "d1={d1} 범위 초과");
        assert!(d2 > 0.0 && d2 < 5.0, "d2={d2} 범위 초과");
        assert!((d1 + d2 - 5.0).abs() < 0.01, "d1+d2는 d_total과 거의 같아야 함");
    }
}

/// Fresnel 계산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum FresnelError {
    #[error("거리는 양수여야 합니다")]
    InvalidDistance,

    #[error("주파수는 양수여야 합니다")]
    InvalidFrequency,

    #[error("데이터 부족: {needed}개 필요, {got}개 보유")]
    InsufficientData { needed: usize, got: usize },

    #[error("신호가 감지되지 않음 (분산 0)")]
    NoSignal,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_geometry() -> FresnelGeometry {
        // TX 신체로부터 3m, 신체 RX로부터 2m, 5 GHz WiFi
        FresnelGeometry::new(3.0, 2.0, 5.0e9).unwrap()
    }

    #[test]
    fn test_wavelength() {
        let g = test_geometry();
        let lambda = g.wavelength();
        assert!((lambda - 0.06).abs() < 0.001); // 5 GHz → 약 60mm
    }

    #[test]
    fn test_fresnel_radius() {
        let g = test_geometry();
        let f1 = g.fresnel_radius(1);
        // F1 = sqrt(λ * d1 * d2 / (d1 + d2))
        let lambda = g.wavelength(); // 실제: 2.998e8 / 5e9 = 0.05996
        let expected = (lambda * 3.0 * 2.0 / 5.0_f64).sqrt();
        assert!((f1 - expected).abs() < 1e-6);
        assert!(f1 > 0.1 && f1 < 0.5); // 합리적인 범위 내
    }

    #[test]
    fn test_phase_change_from_displacement() {
        let g = test_geometry();
        // 5 GHz 대역에서 5mm 흉벽 변위
        let delta_phi = g.phase_change(0.005);
        // ΔΦ = 2π * 2 * 0.005 / λ
        let lambda = g.wavelength();
        let expected = 2.0 * PI * 2.0 * 0.005 / lambda;
        assert!((delta_phi - expected).abs() < 1e-6);
    }

    #[test]
    fn test_amplitude_variation_breathing_range() {
        let g = test_geometry();
        // 5mm 변위는 감지 가능한 변화를 만들어야 함
        let var_5mm = g.expected_amplitude_variation(0.005);
        assert!(var_5mm > 0.01, "5mm는 측정 가능한 변화를 만들어야 함");

        // 10mm는 더 큰 변화를 만들어야 함
        let var_10mm = g.expected_amplitude_variation(0.010);
        assert!(var_10mm > var_5mm || (var_10mm - var_5mm).abs() < 0.1);
    }

    #[test]
    fn test_breathing_confidence() {
        let g = test_geometry();
        let estimator = FresnelBreathingEstimator::new(g.clone());

        // 예상 호흡 범위와 일치하는 신호 → 높은 신뢰도
        let expected_var = g.expected_amplitude_variation(0.007);
        let conf = estimator.breathing_confidence(expected_var);
        assert!(conf > 0.5, "예상 호흡 변화량은 높은 신뢰도를 주어야 함");

        // 변화 없음 → 낮은 신뢰도
        let conf_zero = estimator.breathing_confidence(0.0);
        assert!(conf_zero < 0.5);
    }

    #[test]
    fn test_breathing_rate_estimation() {
        let g = test_geometry();
        let estimator = FresnelBreathingEstimator::new(g);

        // 16 BPM (0.267 Hz)으로 30초간의 호흡 신호 생성
        let sample_rate = 100.0; // Hz
        let duration = 30.0;
        let n = (sample_rate * duration) as usize;
        let breathing_freq = 0.267; // 16 BPM

        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sample_rate;
                0.5 + 0.1 * (2.0 * PI * breathing_freq * t).sin()
            })
            .collect();

        let result = estimator
            .estimate_breathing_rate(&signal, sample_rate)
            .unwrap();

        // 약 16 BPM을 감지해야 함 (오차 범위 2 BPM 내)
        assert!(
            (result.rate_bpm - 16.0).abs() < 2.0,
            "16 BPM 예상, 실제 결과: {:.1}",
            result.rate_bpm
        );
        assert!(result.confidence > 0.3);
        assert!(result.autocorrelation_peak > 0.5);
    }

    #[test]
    fn test_invalid_geometry() {
        assert!(FresnelGeometry::new(-1.0, 2.0, 5e9).is_err());
        assert!(FresnelGeometry::new(1.0, 0.0, 5e9).is_err());
        assert!(FresnelGeometry::new(1.0, 2.0, 0.0).is_err());
    }

    #[test]
    fn test_insufficient_data() {
        let g = test_geometry();
        let estimator = FresnelBreathingEstimator::new(g);
        let short_signal = vec![1.0; 5];
        assert!(matches!(
            estimator.estimate_breathing_rate(&short_signal, 100.0),
            Err(FresnelError::InsufficientData { .. })
        ));
    }
}
