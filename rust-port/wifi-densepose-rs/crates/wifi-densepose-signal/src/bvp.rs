//! 신체 속도 프로필 (Body Velocity Profile, BVP) 추출 모듈.
//!
//! BVP는 서로 다른 신체 부위가 각기 다른 속도로 움직이는 양상을 인코딩하는 
//! 도메인 독립적인 2D 표현(속도 × 시간)입니다. BVP는 원시 CSI 값 대신 
//! 속도 분포를 포착하기 때문에, 다양한 환경(다른 방, 가구 배치, AP 위치)에서도 
//! 뛰어난 일반화 성능을 가집니다.
//!
//! # 알고리즘
//! 1. 각 서브캐리어의 시간적 진폭 스트림에 STFT를 적용합니다.
//! 2. `v = f_doppler * λ / 2` 식을 사용하여 주파수 빈을 속도로 매핑합니다.
//! 3. 서브캐리어 전반의 |STFT| 결과값을 집계하여 BVP를 형성합니다.
//!
//! # 참고 문헌
//! - Widar 3.0: 제로-에포트 교차 도메인 제스처 인식 (MobiSys 2019)

use ndarray::Array2;
use num_complex::Complex64;
use ruvector_attention::ScaledDotProductAttention;
use ruvector_attention::traits::Attention;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// BVP 추출 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct BvpConfig {
    /// STFT 윈도우 크기 (샘플 수)
    pub window_size: usize,
    /// STFT 홉(hop) 크기 (샘플 수)
    pub hop_size: usize,
    /// 속도 매핑을 위한 Hz 단위의 반송파 주파수
    pub carrier_frequency: f64,
    /// 출력할 속도 빈(bin)의 수
    pub n_velocity_bins: usize,
    /// 분해 가능한 최대 속도 (m/s)
    pub max_velocity: f64,
}

impl Default for BvpConfig {
    fn default() -> Self {
        Self {
            window_size: 128,
            hop_size: 32,
            carrier_frequency: 5.0e9,
            n_velocity_bins: 64,
            max_velocity: 2.0,
        }
    }
}

/// 신체 속도 프로필 결과 구조체.
#[derive(Debug, Clone)]
pub struct BodyVelocityProfile {
    /// BVP 행렬: (속도 빈 수 × 시간 프레임 수)
    /// 각 열은 특정 시점에서의 속도 분포를 나타냅니다.
    pub data: Array2<f64>,
    /// 각 행 빈에 해당하는 m/s 단위의 속도 값 목록
    pub velocity_bins: Vec<f64>,
    /// 시간 프레임의 수
    pub n_time: usize,
    /// 시간 해상도 (프레임당 초)
    pub time_resolution: f64,
    /// 속도 해상도 (빈당 m/s)
    pub velocity_resolution: f64,
}

/// 시간적 CSI 데이터로부터 신체 속도 프로필을 추출합니다.
///
/// `csi_temporal`: (샘플 수 × 서브캐리어 수) 진폭 행렬
/// `sample_rate`: Hz 단위의 샘플링 속도
pub fn extract_bvp(
    csi_temporal: &Array2<f64>,
    sample_rate: f64,
    config: &BvpConfig,
) -> Result<BodyVelocityProfile, BvpError> {
    let (n_samples, n_sc) = csi_temporal.dim();

    if n_samples < config.window_size {
        return Err(BvpError::InsufficientSamples {
            needed: config.window_size,
            got: n_samples,
        });
    }
    if n_sc == 0 {
        return Err(BvpError::NoSubcarriers);
    }
    if config.hop_size == 0 || config.window_size == 0 {
        return Err(BvpError::InvalidConfig("윈도우 크기와 홉 크기는 0보다 커야 합니다".into()));
    }

    let wavelength = 2.998e8 / config.carrier_frequency;
    let n_frames = (n_samples - config.window_size) / config.hop_size + 1;
    let n_fft_bins = config.window_size / 2 + 1;

    // Hann 윈도우 생성
    let window: Vec<f64> = (0..config.window_size)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (config.window_size - 1) as f64).cos()))
        .collect();

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(config.window_size);

    // 각 서브캐리어에 대해 STFT 크기를 계산한 후 집계
    let mut aggregated = Array2::zeros((n_fft_bins, n_frames));

    for sc in 0..n_sc {
        let col: Vec<f64> = csi_temporal.column(sc).to_vec();

        // 이 서브캐리어의 DC 성분 제거
        let mean: f64 = col.iter().sum::<f64>() / col.len() as f64;

        for frame in 0..n_frames {
            let start = frame * config.hop_size;

            let mut buffer: Vec<Complex64> = col[start..start + config.window_size]
                .iter()
                .zip(window.iter())
                .map(|(&s, &w)| Complex64::new((s - mean) * w, 0.0))
                .collect();

            fft.process(&mut buffer);

            // 서브캐리어 전반의 크기 누적
            for bin in 0..n_fft_bins {
                aggregated[[bin, frame]] += buffer[bin].norm();
            }
        }
    }

    // 서브캐리어 수로 정규화
    aggregated /= n_sc as f64;

    // FFT 빈을 속도 빈으로 매핑
    let freq_resolution = sample_rate / config.window_size as f64;
    let velocity_resolution = config.max_velocity * 2.0 / config.n_velocity_bins as f64;

    let velocity_bins: Vec<f64> = (0..config.n_velocity_bins)
        .map(|i| -config.max_velocity + i as f64 * velocity_resolution)
        .collect();

    // v = f_doppler * λ / 2 식을 사용하여 FFT 빈을 속도 빈으로 리샘플링
    let mut bvp = Array2::zeros((config.n_velocity_bins, n_frames));

    for (v_idx, &velocity) in velocity_bins.iter().enumerate() {
        // 속도를 도플러 주파수로 변환
        let doppler_freq = 2.0 * velocity / wavelength;
        // FFT 빈 인덱스로 변환
        let fft_bin = (doppler_freq.abs() / freq_resolution).round() as usize;

        if fft_bin < n_fft_bins {
            for frame in 0..n_frames {
                bvp[[v_idx, frame]] = aggregated[[fft_bin, frame]];
            }
        }
    }

    Ok(BodyVelocityProfile {
        data: bvp,
        velocity_bins,
        n_time: n_frames,
        time_resolution: config.hop_size as f64 / sample_rate,
        velocity_resolution,
    })
}

/// BVP 추출 과정에서 발생할 수 있는 에러들.
#[derive(Debug, thiserror::Error)]
pub enum BvpError {
    #[error("샘플 부족: {needed}개 필요, {got}개 보유")]
    InsufficientSamples { needed: usize, got: usize },

    #[error("입력에 서브캐리어가 없습니다")]
    NoSubcarriers,

    #[error("유효하지 않은 설정: {0}")]
    InvalidConfig(String),
}

/// 서브캐리어 전반에 걸쳐 어텐션 가중치가 적용된 BVP 집계를 계산합니다.
///
/// ScaledDotProductAttention을 사용하여 각 서브캐리어의 속도 프로필에 
/// 전체 신체 움직임 쿼리와의 관련성에 따른 가중치를 부여합니다. 
/// 다중 경로 소멸(multipath nulls) 상태의 서브캐리어는 자동으로 낮은 어텐션 가중치를 받게 됩니다.
///
/// # 인자
/// * `stft_rows` - 서브캐리어별 STFT 크기: `[속도 빈 수]` 슬라이스의 벡터
/// * `sensitivity` - 서브캐리어별 민감도 점수 (높을수록 움직임에 더 잘 반응함)
/// * `n_velocity_bins` - 속도 빈의 수 (어텐션의 차원 d)
///
/// # 반환값
/// 길이가 n_velocity_bins인 어텐션 가중치가 적용된 BVP (Vec<f32>)
pub fn attention_weighted_bvp(
    stft_rows: &[Vec<f32>],
    sensitivity: &[f32],
    n_velocity_bins: usize,
) -> Vec<f32> {
    if stft_rows.is_empty() || n_velocity_bins == 0 {
        return vec![0.0; n_velocity_bins];
    }

    let attn = ScaledDotProductAttention::new(n_velocity_bins);
    let sens_sum: f32 = sensitivity.iter().sum::<f32>().max(1e-9);

    // 쿼리(Query): 모든 서브캐리어 프로필의 민감도 가중 평균
    let query: Vec<f32> = (0..n_velocity_bins)
        .map(|v| {
            stft_rows
                .iter()
                .zip(sensitivity.iter())
                .map(|(row, &s)| {
                    row.get(v).copied().unwrap_or(0.0) * s
                })
                .sum::<f32>()
                / sens_sum
        })
        .collect();

    let keys: Vec<&[f32]> = stft_rows.iter().map(|r| r.as_slice()).collect();
    let values: Vec<&[f32]> = stft_rows.iter().map(|r| r.as_slice()).collect();

    attn.compute(&query, &keys, &values)
        .unwrap_or_else(|_| {
            // 폴백(Fallback): 일반 가중치 합산
            (0..n_velocity_bins)
                .map(|v| {
                    stft_rows
                        .iter()
                        .zip(sensitivity.iter())
                        .map(|(row, &s)| row.get(v).copied().unwrap_or(0.0) * s)
                        .sum::<f32>()
                        / sens_sum
                })
                .collect()
        })
}

#[cfg(test)]
mod attn_bvp_tests {
    use super::*;

    #[test]
    fn attention_bvp_output_shape() {
        let n_sc = 4_usize;
        let n_vbins = 8_usize;
        let stft_rows: Vec<Vec<f32>> = (0..n_sc)
            .map(|i| vec![i as f32 * 0.1; n_vbins])
            .collect();
        let sensitivity = vec![0.9_f32, 0.1, 0.8, 0.2];
        let bvp = attention_weighted_bvp(&stft_rows, &sensitivity, n_vbins);
        assert_eq!(bvp.len(), n_vbins);
        assert!(bvp.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn attention_bvp_empty_input() {
        let bvp = attention_weighted_bvp(&[], &[], 8);
        assert_eq!(bvp.len(), 8);
        assert!(bvp.iter().all(|&x| x == 0.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bvp_dimensions() {
        let n_samples = 1000;
        let n_sc = 10;
        let csi = Array2::from_shape_fn((n_samples, n_sc), |(t, sc)| {
            let freq = 1.0 + sc as f64 * 0.3;
            (2.0 * PI * freq * t as f64 / 100.0).sin()
        });

        let config = BvpConfig {
            window_size: 128,
            hop_size: 32,
            n_velocity_bins: 64,
            ..Default::default()
        };

        let bvp = extract_bvp(&csi, 100.0, &config).unwrap();
        assert_eq!(bvp.data.dim().0, 64); // 속도 빈
        let expected_frames = (1000 - 128) / 32 + 1;
        assert_eq!(bvp.n_time, expected_frames);
        assert_eq!(bvp.velocity_bins.len(), 64);
    }

    #[test]
    fn test_bvp_velocity_range() {
        let csi = Array2::from_shape_fn((500, 5), |(t, _)| (t as f64 * 0.05).sin());

        let config = BvpConfig {
            max_velocity: 3.0,
            n_velocity_bins: 60,
            window_size: 64,
            hop_size: 16,
            ..Default::default()
        };

        let bvp = extract_bvp(&csi, 100.0, &config).unwrap();

        // 속도 빈은 [-3.0, +3.0) 범위를 커버해야 함
        assert!(bvp.velocity_bins[0] < 0.0);
        assert!(*bvp.velocity_bins.last().unwrap() > 0.0);
        assert!((bvp.velocity_bins[0] - (-3.0)).abs() < 0.2);
    }

    #[test]
    fn test_static_scene_low_velocity() {
        // 상수 신호 → 도플러 없음 → BVP는 속도 0에서 피크여야 함
        let csi = Array2::from_elem((500, 10), 1.0);

        let config = BvpConfig {
            window_size: 64,
            hop_size: 32,
            n_velocity_bins: 32,
            max_velocity: 1.0,
            ..Default::default()
        };

        let bvp = extract_bvp(&csi, 100.0, &config).unwrap();

        // DC 제거 및 윈도우 적용 후, 상수 신호는 모든 도플러 주파수에서 
        // 거의 0에 가까운 에너지를 가져야 함
        let total_energy: f64 = bvp.data.iter().sum();
        // DC가 제거된 상수 신호의 경우, 총 에너지는 매우 작아야 함
        assert!(
            total_energy < 1.0,
            "정지 상태의 장면은 낮은 도플러 에너지를 가져야 함, 실제값: {}",
            total_energy
        );
    }

    #[test]
    fn test_moving_body_nonzero_velocity() {
        // 사인파 형태의 진폭 변조는 움직임을 시뮬레이션함 → 도플러 에너지 발생
        let n = 1000;
        let motion_freq = 5.0; // Hz
        let csi = Array2::from_shape_fn((n, 8), |(t, _)| {
            1.0 + 0.5 * (2.0 * PI * motion_freq * t as f64 / 100.0).sin()
        });

        let config = BvpConfig {
            window_size: 128,
            hop_size: 32,
            n_velocity_bins: 64,
            max_velocity: 2.0,
            ..Default::default()
        };

        let bvp = extract_bvp(&csi, 100.0, &config).unwrap();
        let total_energy: f64 = bvp.data.iter().sum();
        assert!(total_energy > 0.0, "움직이는 신체는 도플러 에너지를 생성해야 함");
    }

    #[test]
    fn test_insufficient_samples() {
        let csi = Array2::from_elem((10, 5), 1.0);
        let config = BvpConfig {
            window_size: 128,
            ..Default::default()
        };
        assert!(matches!(
            extract_bvp(&csi, 100.0, &config),
            Err(BvpError::InsufficientSamples { .. })
        ));
    }

    #[test]
    fn test_time_resolution() {
        let csi = Array2::from_elem((500, 5), 1.0);
        let config = BvpConfig {
            window_size: 64,
            hop_size: 32,
            ..Default::default()
        };

        let bvp = extract_bvp(&csi, 100.0, &config).unwrap();
        assert!((bvp.time_resolution - 0.32).abs() < 1e-6); // 32/100
    }
}
