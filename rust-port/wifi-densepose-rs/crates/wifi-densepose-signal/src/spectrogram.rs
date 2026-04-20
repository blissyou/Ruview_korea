//! CSI 스펙트로그램 생성 모듈
//!
//! 시간적 CSI 진폭 스트림에 단시간 푸리에 변환(STFT)을 적용하여 
//! 2D 시간-주파수 행렬을 구축합니다. 생성된 스펙트로그램은 
//! CNN 기반 WiFi 행동 인식의 표준 입력 형식으로 사용됩니다.
//!
//! # 참고 문헌
//! - 2018년 이후 거의 모든 CNN 기반 WiFi 센싱 논문에서 사용됨

use ndarray::Array2;
use num_complex::Complex64;
use ruvector_attn_mincut::attn_mincut;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// 스펙트로그램 생성 설정 구조체.
#[derive(Debug, Clone)]
pub struct SpectrogramConfig {
    /// FFT 윈도우 크기 (프레임당 샘플 수)
    pub window_size: usize,
    /// 홉(Hop) 크기 (연속된 프레임 간의 단계). 작을수록 중첩이 많아짐.
    pub hop_size: usize,
    /// 적용할 윈도우 함수
    pub window_fn: WindowFunction,
    /// 전력(진폭 제곱)을 계산할지, 단순히 진폭 크기를 계산할지 여부
    pub power: bool,
}

impl Default for SpectrogramConfig {
    fn default() -> Self {
        Self {
            window_size: 256,
            hop_size: 64,
            window_fn: WindowFunction::Hann,
            power: true,
        }
    }
}

/// 윈도우 함수 유형.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFunction {
    /// 사각형 (윈도잉 없음)
    Rectangular,
    /// Hann 윈도우 (cosine-squared taper)
    Hann,
    /// Hamming 윈도우
    Hamming,
    /// Blackman 윈도우 (낮은 사이드로브 레벨)
    Blackman,
}

/// 스펙트로그램 계산 결과 구조체.
#[derive(Debug, Clone)]
pub struct Spectrogram {
    /// 전력/진폭 값: 행 = 주파수 빈(bin), 열 = 시간 프레임.
    /// 양의 주파수(0에서 Nyquist까지)만 포함하므로, 행 = window_size/2 + 1.
    pub data: Array2<f64>,
    /// 주파수 빈의 수
    pub n_freq: usize,
    /// 시간 프레임의 수
    pub n_time: usize,
    /// 주파수 해상도 (빈당 Hz)
    pub freq_resolution: f64,
    /// 시간 해상도 (프레임당 초)
    pub time_resolution: f64,
}

/// 1차원 신호의 스펙트로그램을 계산합니다.
///
/// CNN 입력으로 적합한 시간-주파수 행렬을 반환합니다.
pub fn compute_spectrogram(
    signal: &[f64],
    sample_rate: f64,
    config: &SpectrogramConfig,
) -> Result<Spectrogram, SpectrogramError> {
    if signal.len() < config.window_size {
        return Err(SpectrogramError::SignalTooShort {
            signal_len: signal.len(),
            window_size: config.window_size,
        });
    }
    if config.hop_size == 0 {
        return Err(SpectrogramError::InvalidHopSize);
    }
    if config.window_size == 0 {
        return Err(SpectrogramError::InvalidWindowSize);
    }

    let n_frames = (signal.len() - config.window_size) / config.hop_size + 1;
    let n_freq = config.window_size / 2 + 1;
    let window = make_window(config.window_fn, config.window_size);

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(config.window_size);

    let mut data = Array2::zeros((n_freq, n_frames));

    for frame in 0..n_frames {
        let start = frame * config.hop_size;
        let end = start + config.window_size;

        // 윈도우 적용 및 복소수로 변환
        let mut buffer: Vec<Complex64> = signal[start..end]
            .iter()
            .zip(window.iter())
            .map(|(&s, &w)| Complex64::new(s * w, 0.0))
            .collect();

        fft.process(&mut buffer);

        // 양의 주파수 성분 저장
        for bin in 0..n_freq {
            let mag = buffer[bin].norm();
            data[[bin, frame]] = if config.power { mag * mag } else { mag };
        }
    }

    Ok(Spectrogram {
        data,
        n_freq,
        n_time: n_frames,
        freq_resolution: sample_rate / config.window_size as f64,
        time_resolution: config.hop_size as f64 / sample_rate,
    })
}

/// 시간적 CSI 행렬로부터 각 서브캐리어별 스펙트로그램을 계산합니다.
///
/// 입력: `csi_temporal`은 (샘플 수 × 서브캐리어 수) 진폭 행렬입니다.
/// 서브캐리어당 하나의 스펙트로그램을 반환합니다.
pub fn compute_multi_subcarrier_spectrogram(
    csi_temporal: &Array2<f64>,
    sample_rate: f64,
    config: &SpectrogramConfig,
) -> Result<Vec<Spectrogram>, SpectrogramError> {
    let (_, n_sc) = csi_temporal.dim();
    let mut spectrograms = Vec::with_capacity(n_sc);

    for sc in 0..n_sc {
        let col: Vec<f64> = csi_temporal.column(sc).to_vec();
        spectrograms.push(compute_spectrogram(&col, sample_rate, config)?);
    }

    Ok(spectrograms)
}

/// 윈도우 함수를 생성합니다.
fn make_window(kind: WindowFunction, size: usize) -> Vec<f64> {
    match kind {
        WindowFunction::Rectangular => vec![1.0; size],
        WindowFunction::Hann => (0..size)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / (size - 1) as f64).cos()))
            .collect(),
        WindowFunction::Hamming => (0..size)
            .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (size - 1) as f64).cos())
            .collect(),
        WindowFunction::Blackman => (0..size)
            .map(|i| {
                let n = (size - 1) as f64;
                0.42 - 0.5 * (2.0 * PI * i as f64 / n).cos()
                    + 0.08 * (4.0 * PI * i as f64 / n).cos()
            })
            .collect(),
    }
}

/// ruvector-attn-mincut을 사용하여 계산된 CSI 스펙트로그램에 어텐션 게이팅(attention-gating)을 적용합니다.
///
/// 각 시간 프레임을 어텐션 토큰으로 취급합니다 (d = 주파수 빈 특징 수, 
/// seq_len = 시간 프레임 토큰 수). 셀프 어텐션(Q=K=V)을 통해 일관된 
/// 신체 움직임 프레임은 통과시키고, 상관관계가 없는 노이즈/간섭 프레임은 억제합니다.
///
/// # 인자
/// * `spectrogram` - 행 우선(Row-major) [n_freq_bins × n_time_frames] f32 슬라이스
/// * `n_freq` - 주파수 빈의 수 (특징 차원 d)
/// * `n_time` - 시간 프레임의 수 (시퀀스 길이)
/// * `lambda` - 게이팅 강도: 0.1 = 약함, 0.3 = 보통, 0.5 = 강함
///
/// # 반환값
/// 게이팅이 적용된 스펙트로그램 (Vec<f32>, 입력과 동일한 형태)
pub fn gate_spectrogram(
    spectrogram: &[f32],
    n_freq: usize,
    n_time: usize,
    lambda: f32,
) -> Vec<f32> {
    debug_assert_eq!(spectrogram.len(), n_freq * n_time,
        "스펙트로그램 길이는 n_freq * n_time과 같아야 합니다");

    if n_freq == 0 || n_time == 0 {
        return spectrogram.to_vec();
    }

    // Q = K = V = spectrogram (시간 프레임에 대한 셀프 어텐션 수행)
    let result = attn_mincut(
        spectrogram,
        spectrogram,
        spectrogram,
        n_freq,  // d = 특징 차원
        n_time,  // seq_len = 시간 토큰 수
        lambda,
        /*tau=*/ 2,
        /*eps=*/ 1e-7_f32,
    );
    result.output
}

/// 스펙트로그램 계산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum SpectrogramError {
    #[error("신호 길이가 윈도우 크기({window_size})에 비해 너무 짧습니다 ({signal_len} 샘플)")]
    SignalTooShort { signal_len: usize, window_size: usize },

    #[error("홉(Hop) 크기는 0보다 커야 합니다")]
    InvalidHopSize,

    #[error("윈도우 크기는 0보다 커야 합니다")]
    InvalidWindowSize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectrogram_dimensions() {
        let sample_rate = 100.0;
        let signal: Vec<f64> = (0..1000)
            .map(|i| (i as f64 / sample_rate * 2.0 * PI * 5.0).sin())
            .collect();

        let config = SpectrogramConfig {
            window_size: 128,
            hop_size: 32,
            window_fn: WindowFunction::Hann,
            power: true,
        };

        let spec = compute_spectrogram(&signal, sample_rate, &config).unwrap();
        assert_eq!(spec.n_freq, 65); // 128/2 + 1
        assert_eq!(spec.n_time, (1000 - 128) / 32 + 1); // 28 프레임
        assert_eq!(spec.data.dim(), (65, 28));
    }

    #[test]
    fn test_single_frequency_peak() {
        // 100 Hz 샘플링에서 순수한 10 Hz 톤 → 빈 10/100*256 ≈ 빈 26에서 피크 발생
        let sample_rate = 100.0;
        let freq = 10.0;
        let signal: Vec<f64> = (0..1024)
            .map(|i| (2.0 * PI * freq * i as f64 / sample_rate).sin())
            .collect();

        let config = SpectrogramConfig {
            window_size: 256,
            hop_size: 128,
            window_fn: WindowFunction::Hann,
            power: true,
        };

        let spec = compute_spectrogram(&signal, sample_rate, &config).unwrap();

        // 첫 번째 프레임에서 피크 주파수 빈 찾기
        let frame = spec.data.column(0);
        let peak_bin = frame
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();

        let peak_freq = peak_bin as f64 * spec.freq_resolution;
        assert!(
            (peak_freq - freq).abs() < spec.freq_resolution * 2.0,
            "피크가 {:.1} Hz에서 발생, 예상값은 {:.1} Hz",
            peak_freq,
            freq
        );
    }

    #[test]
    fn test_window_functions_symmetric() {
        for wf in [
            WindowFunction::Hann,
            WindowFunction::Hamming,
            WindowFunction::Blackman,
        ] {
            let w = make_window(wf, 64);
            for i in 0..32 {
                assert!(
                    (w[i] - w[63 - i]).abs() < 1e-10,
                    "{:?} 함수가 인덱스 {}에서 대칭이 아님",
                    wf,
                    i
                );
            }
        }
    }

    #[test]
    fn test_rectangular_window_all_ones() {
        let w = make_window(WindowFunction::Rectangular, 100);
        assert!(w.iter().all(|&v| (v - 1.0).abs() < 1e-10));
    }

    #[test]
    fn test_signal_too_short() {
        let signal = vec![1.0; 10];
        let config = SpectrogramConfig {
            window_size: 256,
            ..Default::default()
        };
        assert!(matches!(
            compute_spectrogram(&signal, 100.0, &config),
            Err(SpectrogramError::SignalTooShort { .. })
        ));
    }

    #[test]
    fn test_multi_subcarrier() {
        let n_samples = 500;
        let n_sc = 8;
        let csi = Array2::from_shape_fn((n_samples, n_sc), |(t, sc)| {
            let freq = 1.0 + sc as f64 * 0.5;
            (2.0 * PI * freq * t as f64 / 100.0).sin()
        });

        let config = SpectrogramConfig {
            window_size: 128,
            hop_size: 64,
            ..Default::default()
        };

        let specs = compute_multi_subcarrier_spectrogram(&csi, 100.0, &config).unwrap();
        assert_eq!(specs.len(), n_sc);
        for spec in &specs {
            assert_eq!(spec.n_freq, 65);
        }
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    #[test]
    fn gate_spectrogram_preserves_shape() {
        let n_freq = 16_usize;
        let n_time = 10_usize;
        let spectrogram: Vec<f32> = (0..n_freq * n_time).map(|i| i as f32 * 0.01).collect();
        let gated = gate_spectrogram(&spectrogram, n_freq, n_time, 0.3);
        assert_eq!(gated.len(), n_freq * n_time);
    }

    #[test]
    fn gate_spectrogram_zero_lambda_is_identity_ish() {
        let n_freq = 8_usize;
        let n_time = 4_usize;
        let spectrogram: Vec<f32> = vec![1.0; n_freq * n_time];
        // 균일한 입력 — 게이팅된 출력도 거의 균일해야 함
        let gated = gate_spectrogram(&spectrogram, n_freq, n_time, 0.01);
        assert_eq!(gated.len(), n_freq * n_time);
        // 모든 값은 유한해야 함
        assert!(gated.iter().all(|x| x.is_finite()));
    }
}
