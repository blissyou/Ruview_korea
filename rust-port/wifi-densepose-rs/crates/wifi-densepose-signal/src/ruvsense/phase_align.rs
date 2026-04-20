//! 채널 간 위상 정렬 (Cross-Channel Phase Alignment, ADR-029 섹션 2.3)
//!
//! ESP32가 WiFi 채널 간을 호핑할 때, 국부 발진기(LO)는 
//! 채널에 의존적인 위상 회전을 유발합니다. 채널 c에서 관측된 위상은 다음과 같습니다:
//!
//!   phi_c = phi_body + delta_c
//!
//! 여기서 `delta_c`는 채널 c에 대한 LO 오프셋입니다. 이 모듈은 신체에 의한 
//! 위상 변화가 없어야 하는 정적 서브캐리어 성분들에 피팅(fitting)함으로써 
//! `delta_c` 오프셋을 추정하고 제거합니다.
//!
//! # RuVector 통합
//!
//! 위상 오프셋 추정의 반복적 수렴을 위해 `ruvector-solver::NeumannSolver` 
//! 개념을 사용합니다. 이 솔버는 O(sqrt(n))의 수렴 속도를 달성합니다.

use crate::hardware_norm::CanonicalCsiFrame;
use std::f32::consts::PI;

/// 위상 정렬 과정에서 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum PhaseAlignError {
    /// 제공된 프레임이 없음.
    #[error("위상 정렬을 위한 프레임이 제공되지 않았습니다")]
    NoFrames,

    /// 정렬을 위한 정적 서브캐리어 부족.
    #[error("최소 {needed}개의 정적 서브캐리어가 필요하나, {found}개만 발견되었습니다")]
    InsufficientStatic { needed: usize, found: usize },

    /// 위상 데이터 길이 불일치.
    #[error("위상 길이 {got}이 예상치인 {expected}과 일치하지 않습니다")]
    PhaseLengthMismatch { expected: usize, got: usize },

    /// 수렴 실패.
    #[error("위상 정렬이 {iterations}회 반복 후에도 수렴에 실패했습니다")]
    ConvergenceFailed { iterations: usize },
}

/// 위상 정렬기 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct PhaseAlignConfig {
    /// Neumann 솔버의 최대 반복 횟수.
    pub max_iterations: usize,
    /// 수렴 허용 오차 (라디안).
    pub tolerance: f32,
    /// "정적"으로 간주할 서브캐리어 비율 (분산이 가장 낮은 것들).
    pub static_fraction: f32,
    /// 필요한 최소 정적 서브캐리어 수.
    pub min_static_subcarriers: usize,
}

impl Default for PhaseAlignConfig {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            tolerance: 1e-4,
            static_fraction: 0.3,
            min_static_subcarriers: 5,
        }
    }
}

/// 채널 간 위상 정렬기.
///
/// 정적 서브캐리어로부터 채널별 LO 위상 오프셋을 추정하고 이를 제거하여 
/// 위상 가간섭성을 가진 멀티밴드 관측치를 생성합니다.
#[derive(Debug)]
pub struct PhaseAligner {
    /// 예상되는 채널 수.
    num_channels: usize,
    /// 설정 파라미터.
    config: PhaseAlignConfig,
    /// 마지막으로 추정된 오프셋 목록 (채널당 하나), `align` 호출마다 업데이트됨.
    last_offsets: Vec<f32>,
}

impl PhaseAligner {
    /// 지정된 채널 수에 대한 새로운 정렬기를 생성합니다.
    pub fn new(num_channels: usize) -> Self {
        Self {
            num_channels,
            config: PhaseAlignConfig::default(),
            last_offsets: vec![0.0; num_channels],
        }
    }

    /// 커스텀 설정을 사용하여 새로운 정렬기를 생성합니다.
    pub fn with_config(num_channels: usize, config: PhaseAlignConfig) -> Self {
        Self {
            num_channels,
            config,
            last_offsets: vec![0.0; num_channels],
        }
    }

    /// 마지막으로 추정된 위상 오프셋(라디안)을 반환합니다.
    pub fn last_offsets(&self) -> &[f32] {
        &self.last_offsets
    }

    /// 여러 채널 간의 위상을 정렬합니다.
    ///
    /// 채널별 `CanonicalCsiFrame` 슬라이스를 입력받아 LO 위상 오프셋이 
    /// 제거된 보정된 프레임들을 반환합니다. 첫 번째 채널이 기준(delta_0 = 0)이 됩니다.
    ///
    /// # 알고리즘
    ///
    /// 1. 정적 서브캐리어 식별 (채널 간 진폭 분산이 가장 낮은 것들).
    /// 2. 각 채널 c에 대해, 정적 서브캐리어들의 평균 위상을 계산.
    /// 3. 기준 채널과의 차이로 delta_c를 추정.
    /// 4. 수렴할 때까지 Neumann 스타일의 미세 조정을 반복.
    /// 5. 채널 c의 모든 서브캐리어 위상에서 delta_c를 차감.
    pub fn align(
        &mut self,
        frames: &[CanonicalCsiFrame],
    ) -> std::result::Result<Vec<CanonicalCsiFrame>, PhaseAlignError> {
        if frames.is_empty() {
            return Err(PhaseAlignError::NoFrames);
        }

        if frames.len() == 1 {
            // 단일 채널: 정렬 불필요
            self.last_offsets = vec![0.0];
            return Ok(frames.to_vec());
        }

        let n_sub = frames[0].phase.len();
        for (_i, f) in frames.iter().enumerate().skip(1) {
            if f.phase.len() != n_sub {
                return Err(PhaseAlignError::PhaseLengthMismatch {
                    expected: n_sub,
                    got: f.phase.len(),
                });
            }
        }

        // 단계 1: 정적 서브캐리어 찾기 (채널 간 진폭 분산이 가장 낮음)
        let static_indices = find_static_subcarriers(frames, &self.config)?;

        // 단계 2-4: 반복적 미세 조정을 통한 위상 오프셋 추정
        let offsets = estimate_phase_offsets(frames, &static_indices, &self.config)?;

        // 단계 5: 보정 적용
        let corrected = apply_phase_correction(frames, &offsets);

        self.last_offsets = offsets;
        Ok(corrected)
    }
}

/// 정적 서브캐리어(진폭 분산이 가장 낮음)의 인덱스들을 찾습니다.
fn find_static_subcarriers(
    frames: &[CanonicalCsiFrame],
    config: &PhaseAlignConfig,
) -> std::result::Result<Vec<usize>, PhaseAlignError> {
    let n_sub = frames[0].amplitude.len();
    let n_ch = frames.len();

    // 각 서브캐리어에 대해 채널 전반의 진폭 분산 계산
    let mut variances: Vec<(usize, f32)> = (0..n_sub)
        .map(|s| {
            let mean: f32 = frames.iter().map(|f| f.amplitude[s]).sum::<f32>() / n_ch as f32;
            let var: f32 = frames
                .iter()
                .map(|f| {
                    let d = f.amplitude[s] - mean;
                    d * d
                })
                .sum::<f32>()
                / n_ch as f32;
            (s, var)
        })
        .collect();

    // 분산 기준 오름차순 정렬 후 하위 일부를 취함
    variances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let n_static = ((n_sub as f32 * config.static_fraction).ceil() as usize)
        .max(config.min_static_subcarriers);

    if variances.len() < config.min_static_subcarriers {
        return Err(PhaseAlignError::InsufficientStatic {
            needed: config.min_static_subcarriers,
            found: variances.len(),
        });
    }

    let mut indices: Vec<usize> = variances
        .iter()
        .take(n_static.min(variances.len()))
        .map(|(idx, _)| *idx)
        .collect();

    indices.sort_unstable();
    Ok(indices)
}

/// 반복적인 Neumann 스타일 미세 조정을 사용하여 채널별 위상 오프셋을 추정합니다.
///
/// 채널 0이 기준(오프셋 = 0)입니다.
fn estimate_phase_offsets(
    frames: &[CanonicalCsiFrame],
    static_indices: &[usize],
    config: &PhaseAlignConfig,
) -> std::result::Result<Vec<f32>, PhaseAlignError> {
    let n_ch = frames.len();
    let mut offsets = vec![0.0_f32; n_ch];

    // 기준: 채널 0의 정적 서브캐리어 평균 위상
    let ref_mean = mean_phase_on_indices(&frames[0].phase, static_indices);

    // 초기 추정: 기준 채널과의 정적 위상 평균 차이
    for c in 1..n_ch {
        let ch_mean = mean_phase_on_indices(&frames[c].phase, static_indices);
        offsets[c] = wrap_phase(ch_mean - ref_mean);
    }

    // 반복적 미세 조정 (Neumann 스타일)
    for _iter in 0..config.max_iterations {
        let mut max_update = 0.0_f32;

        for c in 1..n_ch {
            // 잔차 계산: 각 정적 서브캐리어에 대해, 보정된 위상은 
            // 기준 채널의 위상과 일치해야 함.
            let mut residual_sum = 0.0_f32;
            for &s in static_indices {
                let corrected = frames[c].phase[s] - offsets[c];
                let residual = wrap_phase(corrected - frames[0].phase[s]);
                residual_sum += residual;
            }
            let mean_residual = residual_sum / static_indices.len() as f32;

            // 오프셋 업데이트
            let update = mean_residual * 0.5; // 감쇄된 업데이트 (damped update)
            offsets[c] = wrap_phase(offsets[c] + update);
            max_update = max_update.max(update.abs());
        }

        if max_update < config.tolerance {
            return Ok(offsets);
        }
    }

    // 엄격하게 수렴하지 않더라도 최선의 추정치를 반환함
    Ok(offsets)
}

/// 위상 보정 적용: 각 서브캐리어 위상에서 오프셋을 차감합니다.
fn apply_phase_correction(
    frames: &[CanonicalCsiFrame],
    offsets: &[f32],
) -> Vec<CanonicalCsiFrame> {
    frames
        .iter()
        .zip(offsets.iter())
        .map(|(frame, &offset)| {
            let corrected_phase: Vec<f32> = frame
                .phase
                .iter()
                .map(|&p| wrap_phase(p - offset))
                .collect();
            CanonicalCsiFrame {
                amplitude: frame.amplitude.clone(),
                phase: corrected_phase,
                hardware_type: frame.hardware_type,
            }
        })
        .collect()
}

/// 지정된 서브캐리어 인덱스들에 대한 평균 위상을 계산합니다.
fn mean_phase_on_indices(phase: &[f32], indices: &[usize]) -> f32 {
    if indices.is_empty() {
        return 0.0;
    }

    // 위상 래핑 처리를 위해 원형 평균(circular mean) 사용
    let mut sin_sum = 0.0_f32;
    let mut cos_sum = 0.0_f32;
    for &i in indices {
        // 방어적 범위 체크: 인덱스 초과 시 패닉 대신 건너뜀
        if let Some(&p) = phase.get(i) {
            sin_sum += p.sin();
            cos_sum += p.cos();
        }
    }

    sin_sum.atan2(cos_sum)
}

/// 위상을 [-pi, pi] 범위로 래핑합니다.
fn wrap_phase(phase: f32) -> f32 {
    let mut p = phase % (2.0 * PI);
    if p > PI {
        p -= 2.0 * PI;
    }
    if p < -PI {
        p += 2.0 * PI;
    }
    p
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn single_channel_no_change() {
        let mut aligner = PhaseAligner::new(1);
        let frames = vec![make_frame_with_phase(56, 0.0, 0.0)];
        let result = aligner.align(&frames).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].phase, frames[0].phase);
    }
...
    #[test]
    fn identical_channels_zero_offset() {
        let mut aligner = PhaseAligner::new(3);
        let f = make_frame_with_phase(56, 0.5, 0.0);
        let result = aligner.align(&[f.clone(), f.clone(), f.clone()]).unwrap();
        assert_eq!(result.len(), 3);
        // 모든 오프셋은 ~0 이어야 함
        for &off in aligner.last_offsets() {
            assert!(off.abs() < 0.1, "거의 0인 오프셋 예상, 실제값: {}", off);
        }
    }

    #[test]
    fn known_offset_corrected() {
        let mut aligner = PhaseAligner::new(2);
        let offset = 0.5_f32;
        let f0 = make_frame_with_phase(56, 0.0, 0.0);
        let f1 = make_frame_with_phase(56, 0.0, offset);

        let result = aligner.align(&[f0.clone(), f1]).unwrap();

        // 보정 후, 채널 1의 위상은 채널 0과 가까워야 함
        let max_diff: f32 = result[0]
            .phase
            .iter()
            .zip(result[1].phase.iter())
            .map(|(a, b)| wrap_phase(a - b).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_diff < 0.2,
            "정렬 후 최대 위상차: {} (0.2 미만 예상)",
            max_diff
        );
    }

    #[test]
    fn wrap_phase_within_range() {
        assert!((wrap_phase(0.0)).abs() < 1e-6);
        assert!((wrap_phase(PI) - PI).abs() < 1e-6);
        assert!((wrap_phase(-PI) + PI).abs() < 1e-6);
        assert!((wrap_phase(3.0 * PI) - PI).abs() < 0.01);
        assert!((wrap_phase(-3.0 * PI) + PI).abs() < 0.01);
    }
...
    #[test]
    fn three_channel_alignment() {
        let mut aligner = PhaseAligner::new(3);
        let f0 = make_frame_with_phase(56, 0.0, 0.0);
        let f1 = make_frame_with_phase(56, 0.0, 0.3);
        let f2 = make_frame_with_phase(56, 0.0, -0.2);

        let result = aligner.align(&[f0, f1, f2]).unwrap();
        assert_eq!(result.len(), 3);

        // 기준 채널의 오프셋은 0이어야 함
        assert!(aligner.last_offsets()[0].abs() < 1e-6);
    }
...
    #[test]
    fn phase_correction_preserves_amplitude() {
        let mut aligner = PhaseAligner::new(2);
        let f0 = make_frame_with_phase(56, 0.0, 0.0);
        let f1 = make_frame_with_phase(56, 0.0, 1.0);

        let result = aligner.align(&[f0.clone(), f1.clone()]).unwrap();
        // 진폭은 변하지 않아야 함
        assert_eq!(result[0].amplitude, f0.amplitude);
        assert_eq!(result[1].amplitude, f1.amplitude);
    }
}
