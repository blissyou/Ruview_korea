//! 멀티밴드 CSI 프레임 퓨전 (Multi-Band CSI Frame Fusion, ADR-029 섹션 2.3)
//!
//! 채널 호핑을 통해 수집된 채널별 CSI 프레임들을 하나의 광대역 가상 스냅샷으로 
//! 집계합니다. 채널당 50ms씩 체류하며 1/6/11 채널을 순회하는 ESP32-S3는 
//! 각 센싱 주기마다 3개의 canonical-56 CSI 행을 생성합니다. 
//! 이 모듈은 이를 중심 주파수 정보와 채널 간 가간섭성(coherence)이 
//! 포함된 단일 `MultiBandCsiFrame`으로 융합합니다.
//!
//! # RuVector 통합
//!
//! - `ruvector-attention`: 채널 간 특징 가중치 부여용 (향후 적용 예정)

use crate::hardware_norm::CanonicalCsiFrame;

/// 멀티밴드 프레임 퓨전 과정에서 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum MultiBandError {
    /// 제공된 채널 프레임이 없음.
    #[error("멀티밴드 퓨전을 위한 채널 프레임이 제공되지 않았습니다")]
    NoFrames,

    /// 채널 간 서브캐리어 수 불일치.
    #[error("서브캐리어 수 불일치: 채널 {channel_idx}은 {got}개이나, 예상치는 {expected}개임")]
    SubcarrierMismatch {
        channel_idx: usize,
        expected: usize,
        got: usize,
    },

    /// 주파수 목록의 길이와 프레임 수가 일치하지 않음.
    #[error("주파수 수({freq_count})가 프레임 수({frame_count})와 일치하지 않습니다")]
    FrequencyCountMismatch { freq_count: usize, frame_count: usize },

    /// 채널 목록에 중복된 주파수가 있음.
    #[error("인덱스 {idx}에서 중복된 주파수 {freq_mhz} MHz 발견")]
    DuplicateFrequency { freq_mhz: u32, idx: usize },
}

/// 한 타임 슬롯에서 단일 노드로부터 얻은 융합된 멀티밴드 CSI.
///
/// 채널별로 하나의 canonical-56 행을 가지며, 중심 주파수 순으로 정렬됩니다. 
/// `coherence` 필드는 채널 간의 일치도(0.0-1.0)를 수량화합니다.
#[derive(Debug, Clone)]
pub struct MultiBandCsiFrame {
    /// 데이터를 생성한 노드 식별자 (0-255).
    pub node_id: u8,
    /// 센싱 주기의 마이크로초 단위 타임스탬프.
    pub timestamp_us: u64,
    /// 채널별로 하나씩 존재하는 canonical-56 CSI 프레임 (주파수 순 정렬).
    pub channel_frames: Vec<CanonicalCsiFrame>,
    /// 각 채널 행에 대응하는 중심 주파수 (MHz).
    pub frequencies_mhz: Vec<u32>,
    /// 채널 간 가간섭성(coherence) 점수 (0.0-1.0).
    pub coherence: f32,
}

/// 멀티밴드 퓨전 프로세스 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct MultiBandConfig {
    /// 동일 센싱 주기의 일부로 간주될 프레임들 간의 마이크로초 단위 시간 윈도우.
    pub window_us: u64,
    /// 주기당 예상되는 채널 수.
    pub expected_channels: usize,
    /// 융합된 프레임을 수락하기 위한 최소 가간섭성 임계값.
    pub min_coherence: f32,
}

impl Default for MultiBandConfig {
    fn default() -> Self {
        Self {
            window_us: 200_000, // 기본 윈도우 200 ms
            expected_channels: 3,
            min_coherence: 0.3,
        }
    }
}

/// 채널별 관측치로부터 `MultiBandCsiFrame`을 구축하기 위한 빌더.
#[derive(Debug)]
pub struct MultiBandBuilder {
    node_id: u8,
    timestamp_us: u64,
    frames: Vec<CanonicalCsiFrame>,
    frequencies: Vec<u32>,
}

impl MultiBandBuilder {
    /// 주어진 노드 ID와 타임스탬프에 대한 새로운 빌더를 생성합니다.
    pub fn new(node_id: u8, timestamp_us: u64) -> Self {
        Self {
            node_id,
            timestamp_us,
            frames: Vec::new(),
            frequencies: Vec::new(),
        }
    }

    /// 지정된 중심 주파수의 채널 관측치를 추가합니다.
    pub fn add_channel(
        mut self,
        frame: CanonicalCsiFrame,
        freq_mhz: u32,
    ) -> Self {
        self.frames.push(frame);
        self.frequencies.push(freq_mhz);
        self
    }

    /// 융합된 멀티밴드 프레임을 구축합니다.
    ///
    /// 입력을 검증하고 주파수 순으로 정렬하며, 채널 간 가간섭성을 계산합니다.
    pub fn build(mut self) -> std::result::Result<MultiBandCsiFrame, MultiBandError> {
        if self.frames.is_empty() {
            return Err(MultiBandError::NoFrames);
        }

        if self.frequencies.len() != self.frames.len() {
            return Err(MultiBandError::FrequencyCountMismatch {
                freq_count: self.frequencies.len(),
                frame_count: self.frames.len(),
            });
        }

        // 중복 주파수 확인
        for i in 0..self.frequencies.len() {
            for j in (i + 1)..self.frequencies.len() {
                if self.frequencies[i] == self.frequencies[j] {
                    return Err(MultiBandError::DuplicateFrequency {
                        freq_mhz: self.frequencies[i],
                        idx: j,
                    });
                }
            }
        }

        // 서브캐리어 수 일관성 검증
        let expected_len = self.frames[0].amplitude.len();
        for (i, frame) in self.frames.iter().enumerate().skip(1) {
            if frame.amplitude.len() != expected_len {
                return Err(MultiBandError::SubcarrierMismatch {
                    channel_idx: i,
                    expected: expected_len,
                    got: frame.amplitude.len(),
                });
            }
        }

        // 주파수 순으로 프레임 정렬
        let mut indices: Vec<usize> = (0..self.frames.len()).collect();
        indices.sort_by_key(|&i| self.frequencies[i]);

        let sorted_frames: Vec<CanonicalCsiFrame> =
            indices.iter().map(|&i| self.frames[i].clone()).collect();
        let sorted_freqs: Vec<u32> =
            indices.iter().map(|&i| self.frequencies[i]).collect();

        self.frames = sorted_frames;
        self.frequencies = sorted_freqs;

        // 채널 간 가간섭성 계산
        let coherence = compute_cross_channel_coherence(&self.frames);

        Ok(MultiBandCsiFrame {
            node_id: self.node_id,
            timestamp_us: self.timestamp_us,
            channel_frames: self.frames,
            frequencies_mhz: self.frequencies,
            coherence,
        })
    }
}

/// 모든 채널 쌍에 대한 진폭 벡터의 평균 피어슨 상관계수(Pearson correlation)를 
/// 통해 채널 간 가간섭성을 계산합니다.
///
/// 1.0은 완벽한 상관관계를 의미하며 [0.0, 1.0] 범위의 값을 반환합니다.
fn compute_cross_channel_coherence(frames: &[CanonicalCsiFrame]) -> f32 {
    if frames.len() < 2 {
        return 1.0; // 단일 채널은 자명하게 가간섭성을 가짐
    }

    let mut total_corr = 0.0_f64;
    let mut pair_count = 0u32;

    for i in 0..frames.len() {
        for j in (i + 1)..frames.len() {
            let corr = pearson_correlation_f32(
                &frames[i].amplitude,
                &frames[j].amplitude,
            );
            total_corr += corr as f64;
            pair_count += 1;
        }
    }

    if pair_count == 0 {
        return 1.0;
    }

    // 상관관계 [-1, 1] 범위를 가간섭성 [0, 1] 범위로 매핑
    let mean_corr = total_corr / pair_count as f64;
    ((mean_corr + 1.0) / 2.0).clamp(0.0, 1.0) as f32
}

/// 두 f32 슬라이스 간의 피어슨 상관계수를 계산합니다.
fn pearson_correlation_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }

    let n_f = n as f32;
    let mean_a: f32 = a[..n].iter().sum::<f32>() / n_f;
    let mean_b: f32 = b[..n].iter().sum::<f32>() / n_f;

    let mut cov = 0.0_f32;
    let mut var_a = 0.0_f32;
    let mut var_b = 0.0_f32;

    for i in 0..n {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }

    let denom = (var_a * var_b).sqrt();
    if denom < 1e-12 {
        return 0.0;
    }

    (cov / denom).clamp(-1.0, 1.0)
}

/// 모든 채널의 진폭 벡터를 하나의 광대역 진폭 벡터로 결합합니다. 
/// 평탄화된(flat) 특징 벡터를 필요로 하는 후속 모델에 유용합니다.
pub fn concatenate_amplitudes(frame: &MultiBandCsiFrame) -> Vec<f32> {
    let total_len: usize = frame.channel_frames.iter().map(|f| f.amplitude.len()).sum();
    let mut out = Vec::with_capacity(total_len);
    for cf in &frame.channel_frames {
        out.extend_from_slice(&cf.amplitude);
    }
    out
}

/// 모든 채널에 걸친 평균 진폭을 계산하여, 멀티밴드 관측치를 평균화한 
/// 단일 canonical 길이의 벡터를 생성합니다.
pub fn mean_amplitude(frame: &MultiBandCsiFrame) -> Vec<f32> {
    if frame.channel_frames.is_empty() {
        return Vec::new();
    }

    let n_sub = frame.channel_frames[0].amplitude.len();
    let n_ch = frame.channel_frames.len() as f32;
    let mut mean = vec![0.0_f32; n_sub];

    for cf in &frame.channel_frames {
        for (i, &val) in cf.amplitude.iter().enumerate() {
            if i < n_sub {
                mean[i] += val;
            }
        }
    }

    for v in &mut mean {
        *v /= n_ch;
    }

    mean
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn build_single_channel() {
        let frame = MultiBandBuilder::new(0, 1000)
            .add_channel(make_frame(56, 1.0), 2412)
            .build()
            .unwrap();
        assert_eq!(frame.node_id, 0);
        assert_eq!(frame.timestamp_us, 1000);
        assert_eq!(frame.channel_frames.len(), 1);
        assert_eq!(frame.frequencies_mhz, vec![2412]);
        assert!((frame.coherence - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn build_three_channels_sorted_by_freq() {
        let frame = MultiBandBuilder::new(1, 2000)
            .add_channel(make_frame(56, 1.0), 2462) // ch 11
            .add_channel(make_frame(56, 1.0), 2412) // ch 1
            .add_channel(make_frame(56, 1.0), 2437) // ch 6
            .build()
            .unwrap();
        assert_eq!(frame.frequencies_mhz, vec![2412, 2437, 2462]);
        assert_eq!(frame.channel_frames.len(), 3);
    }
...
    #[test]
    fn coherence_identical_channels() {
        let f = make_frame(56, 1.0);
        let frame = MultiBandBuilder::new(0, 0)
            .add_channel(f.clone(), 2412)
            .add_channel(f.clone(), 2437)
            .build()
            .unwrap();
        // 동일한 채널들은 가간섭성이 1.0이어야 함
        assert!((frame.coherence - 1.0).abs() < 0.01);
    }

    #[test]
    fn coherence_orthogonal_channels() {
        let n = 56;
        let amp_a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).sin()).collect();
        let amp_b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).cos()).collect();
        let ph = vec![0.0_f32; n];

        let frame = MultiBandBuilder::new(0, 0)
            .add_channel(make_canonical(amp_a, ph.clone()), 2412)
            .add_channel(make_canonical(amp_b, ph), 2437)
            .build()
            .unwrap();
        // 직교 신호들은 더 낮은 가간섭성을 생성해야 함
        assert!(frame.coherence < 0.9);
    }
...
    #[test]
    fn mean_amplitude_correct() {
        let n = 4;
        let f1 = make_canonical(vec![1.0, 2.0, 3.0, 4.0], vec![0.0; n]);
        let f2 = make_canonical(vec![3.0, 4.0, 5.0, 6.0], vec![0.0; n]);
        let frame = MultiBandBuilder::new(0, 0)
            .add_channel(f1, 2412)
            .add_channel(f2, 2437)
            .build()
            .unwrap();
        let m = mean_amplitude(&frame);
        assert_eq!(m.len(), 4);
        assert!((m[0] - 2.0).abs() < 1e-6);
        assert!((m[1] - 3.0).abs() < 1e-6);
        assert!((m[2] - 4.0).abs() < 1e-6);
        assert!((m[3] - 5.0).abs() < 1e-6);
    }
...
    #[test]
    fn pearson_correlation_perfect() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let b = vec![2.0_f32, 4.0, 6.0, 8.0, 10.0];
        let r = pearson_correlation_f32(&a, &b);
        assert!((r - 1.0).abs() < 1e-5);
    }

    #[test]
    fn pearson_correlation_negative() {
        let a = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let b = vec![5.0_f32, 4.0, 3.0, 2.0, 1.0];
        let r = pearson_correlation_f32(&a, &b);
        assert!((r + 1.0).abs() < 1e-5);
    }
...
}
