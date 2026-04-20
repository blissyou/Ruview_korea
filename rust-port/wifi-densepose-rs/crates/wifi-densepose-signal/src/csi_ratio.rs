//! 공액 곱셈 (CSI 비율 모델)
//!
//! 안테나 쌍 간에 `H_i[k] * conj(H_j[k])`를 계산하여 반송파 주파수 오프셋(CFO), 
//! 샘플링 주파수 오프셋(SFO) 및 패킷 감지 지연을 제거합니다. 
//! 결과 위상은 하드웨어 결함이 아닌 순수한 환경 변화(사람의 움직임)만을 반영합니다.
//!
//! # 참고 문헌
//! - SpotFi: WiFi를 이용한 데시미터 수준의 위치 측정 (SIGCOMM 2015)
//! - IndoTrack: 장치 없는 실내 사람 추적 (MobiCom 2017)

use ndarray::Array2;
use num_complex::Complex64;

/// 두 안테나 스트림 간의 CSI 비율을 계산합니다.
///
/// 각 서브캐리어 k에 대해: `ratio[k] = H_ref[k] * conj(H_target[k])`
///
/// 이 연산은 두 안테나에 공통적으로 나타나는 하드웨어 위상 오프셋(CFO, SFO, PDD)을 제거하고, 
/// 환경을 통한 신호 전파로 인해 발생하는 경로 차이 위상만을 보존합니다.
pub fn conjugate_multiply(
    h_ref: &[Complex64],
    h_target: &[Complex64],
) -> Result<Vec<Complex64>, CsiRatioError> {
    if h_ref.len() != h_target.len() {
        return Err(CsiRatioError::LengthMismatch {
            ref_len: h_ref.len(),
            target_len: h_target.len(),
        });
    }
    if h_ref.is_empty() {
        return Err(CsiRatioError::EmptyInput);
    }

    Ok(h_ref
        .iter()
        .zip(h_target.iter())
        .map(|(r, t)| r * t.conj())
        .collect())
}

/// 다중 안테나 CSI 스냅샷으로부터 모든 안테나 쌍에 대한 CSI 비율 행렬을 계산합니다.
///
/// 입력: `csi_complex`는 (안테나 수 × 서브캐리어 수) 형태의 복소수 CSI 데이터입니다.
/// 출력: j > i인 각 쌍 (i, j)에 대해 공액 곱셈된 값들의 행입니다.
/// (쌍의 수 × 서브캐리어 수) 형태의 행렬을 반환합니다.
pub fn compute_ratio_matrix(csi_complex: &Array2<Complex64>) -> Result<Array2<Complex64>, CsiRatioError> {
    let (n_ant, n_sc) = csi_complex.dim();
    if n_ant < 2 {
        return Err(CsiRatioError::InsufficientAntennas { count: n_ant });
    }

    let n_pairs = n_ant * (n_ant - 1) / 2;
    let mut ratio_matrix = Array2::zeros((n_pairs, n_sc));
    let mut pair_idx = 0;

    for i in 0..n_ant {
        for j in (i + 1)..n_ant {
            let ref_row: Vec<Complex64> = csi_complex.row(i).to_vec();
            let target_row: Vec<Complex64> = csi_complex.row(j).to_vec();
            let ratio = conjugate_multiply(&ref_row, &target_row)?;
            for (k, &val) in ratio.iter().enumerate() {
                ratio_matrix[[pair_idx, k]] = val;
            }
            pair_idx += 1;
        }
    }

    Ok(ratio_matrix)
}

/// CSI 비율 행렬로부터 정제된 진폭 및 위상을 추출합니다.
///
/// (진폭, 위상) 쌍을 반환하며, 각각은 (쌍의 수 × 서브캐리어 수) 형태입니다.
pub fn ratio_to_amplitude_phase(ratio: &Array2<Complex64>) -> (Array2<f64>, Array2<f64>) {
    let (nrows, ncols) = ratio.dim();
    let mut amplitude = Array2::zeros((nrows, ncols));
    let mut phase = Array2::zeros((nrows, ncols));

    for ((i, j), val) in ratio.indexed_iter() {
        amplitude[[i, j]] = val.norm();
        phase[[i, j]] = val.arg();
    }

    (amplitude, phase)
}

/// CSI 비율 계산 중 발생할 수 있는 에러
#[derive(Debug, thiserror::Error)]
pub enum CsiRatioError {
    #[error("안테나 스트림 길이 불일치: 기준={ref_len}, 대상={target_len}")]
    LengthMismatch { ref_len: usize, target_len: usize },

    #[error("입력 데이터가 비어있습니다")]
    EmptyInput,

    #[error("최소 2개의 안테나가 필요합니다. (보유: {count}개)")]
    InsufficientAntennas { count: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_conjugate_multiply_cancels_common_phase() {
        // 두 안테나가 동일한 CFO 위상 오프셋 θ를 본다고 가정함.
        // H_1[k] = A1 * exp(j*(φ1 + θ)),  H_2[k] = A2 * exp(j*(φ2 + θ))
        // ratio = H_1 * conj(H_2) = A1*A2 * exp(j*(φ1 - φ2))
        // 공통 오프셋 θ가 제거됨.
        let cfo_offset = 1.7; // 임의의 CFO 위상
        let phi1 = 0.3;
        let phi2 = 0.8;

        let h1 = vec![Complex64::from_polar(2.0, phi1 + cfo_offset)];
        let h2 = vec![Complex64::from_polar(3.0, phi2 + cfo_offset)];

        let ratio = conjugate_multiply(&h1, &h2).unwrap();
        let result_phase = ratio[0].arg();
        let result_amp = ratio[0].norm();

        // 위상은 φ1 - φ2여야 하며, CFO는 취소되어야 함
        assert!((result_phase - (phi1 - phi2)).abs() < 1e-10);
        // 진폭은 A1 * A2여야 함
        assert!((result_amp - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_ratio_matrix_pair_count() {
        // 3개 안테나 → 3개 쌍, 4개 안테나 → 6개 쌍
        let csi = Array2::from_shape_fn((3, 10), |(i, j)| {
            Complex64::from_polar(1.0, (i * 10 + j) as f64 * 0.1)
        });

        let ratio = compute_ratio_matrix(&csi).unwrap();
        assert_eq!(ratio.dim(), (3, 10)); // C(3,2) = 3 쌍

        let csi4 = Array2::from_shape_fn((4, 8), |(i, j)| {
            Complex64::from_polar(1.0, (i * 8 + j) as f64 * 0.1)
        });
        let ratio4 = compute_ratio_matrix(&csi4).unwrap();
        assert_eq!(ratio4.dim(), (6, 8)); // C(4,2) = 6 쌍
    }

    #[test]
    fn test_ratio_preserves_path_difference() {
        // 거리 d만큼 떨어진 두 안테나, 각도 θ로부터의 신호
        // 위상차 = 2π * d * sin(θ) / λ
        let wavelength = 0.06; // 5 GHz
        let antenna_spacing = 0.025; // 2.5 cm
        let arrival_angle = PI / 6.0; // 30도

        let path_diff_phase = 2.0 * PI * antenna_spacing * arrival_angle.sin() / wavelength;
        let cfo = 2.5; // 큰 CFO 값

        let n_sc = 56;
        let csi = Array2::from_shape_fn((2, n_sc), |(ant, k)| {
            let sc_phase = k as f64 * 0.05; // 서브캐리어 의존적 위상
            let ant_phase = if ant == 0 { 0.0 } else { path_diff_phase };
            Complex64::from_polar(1.0, sc_phase + ant_phase + cfo)
        });

        let ratio = compute_ratio_matrix(&csi).unwrap();
        let (_, phase) = ratio_to_amplitude_phase(&ratio);

        // 모든 서브캐리어가 동일한 경로 차이 위상을 보여야 함
        for j in 0..n_sc {
            assert!(
                (phase[[0, j]] - (-path_diff_phase)).abs() < 1e-10,
                "서브캐리어 {} 위상={}, 예상값={}",
                j, phase[[0, j]], -path_diff_phase
            );
        }
    }

    #[test]
    fn test_single_antenna_error() {
        let csi = Array2::from_shape_fn((1, 10), |(_, j)| {
            Complex64::new(j as f64, 0.0)
        });
        assert!(matches!(
            compute_ratio_matrix(&csi),
            Err(CsiRatioError::InsufficientAntennas { .. })
        ));
    }

    #[test]
    fn test_length_mismatch() {
        let h1 = vec![Complex64::new(1.0, 0.0); 10];
        let h2 = vec![Complex64::new(1.0, 0.0); 5];
        assert!(matches!(
            conjugate_multiply(&h1, &h2),
            Err(CsiRatioError::LengthMismatch { .. })
        ));
    }
}
