//! 멀티스테틱 관측점 퓨전 (Multistatic Viewpoint Fusion, ADR-029 섹션 2.4)
//!
//! TDMA 메시 내의 N개 ESP32 노드를 통해, 각 센싱 주기마다 N개의 
//! `MultiBandCsiFrame`이 생성됩니다. 이 모듈은 어텐션 기반의 노드 간 가중치 부여 
//! 방식을 사용하여 이를 하나의 `FusedSensingFrame`으로 융합합니다.
//!
//! # 알고리즘
//!
//! 1. 현재 센싱 주기로부터 N개의 `MultiBandCsiFrame`을 수집합니다.
//! 2. 노드 간 어텐션을 위해 `ruvector-attn-mincut`을 사용합니다: 여러 노드에 걸쳐 
//!    상관관계가 있는 움직임 에너지(신체 반사)를 보이는 셀은 증폭하고, 
//!    단일 노드에서만 나타나는 에너지(다중 경로 노이즈)는 억제합니다.
//! 3. `ruvector-mincut::DynamicMinCut`을 통한 다인원 분리는 링크 간 상관관계 그래프를 
//!    구축하고 이를 K개의 인원 클러스터로 분할합니다.
//!
//! # RuVector 통합
//!
//! - `ruvector-attn-mincut`: 노드 간 스펙트로그램 어텐션 게이팅용
//! - `ruvector-mincut`: 인원 분리용 (DynamicMinCut)

use super::multiband::MultiBandCsiFrame;

/// 멀티스테틱 퓨전 과정에서 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum MultistaticError {
    /// 노드 프레임이 제공되지 않음.
    #[error("멀티스테틱 퓨전을 위한 노드 프레임이 제공되지 않았습니다")]
    NoFrames,

    /// 멀티스테틱 모드를 위한 노드 수 부족 (최소 2개 필요).
    #[error("멀티스테틱 퓨전을 위해서는 최소 2개의 노드가 필요합니다. (보유: {0}개)")]
    InsufficientNodes(usize),

    /// 가드 인터벌(guard interval)을 초과하는 타임스탬프 불일치.
    #[error("타임스탬프 분산 {spread_us} us가 가드 인터벌 {guard_us} us를 초과했습니다")]
    TimestampMismatch { spread_us: u64, guard_us: u64 },

    /// 퓨전 입력 데이터의 차원 불일치.
    #[error("차원 불일치: 노드 {node_idx}의 서브캐리어 수는 {got}개이며, 예상치인 {expected}개와 다릅니다")]
    DimensionMismatch {
        node_idx: usize,
        expected: usize,
        got: usize,
    },
}

/// 한 센싱 주기에서 모든 노드로부터 얻은 융합된 센싱 프레임.
///
/// 멀티스테틱 퓨전 단계의 주요 출력물이며, 모델 추론 및 
/// 포즈 트래커의 입력으로 사용됩니다.
#[derive(Debug, Clone)]
pub struct FusedSensingFrame {
    /// 마이크로초 단위의 이 센싱 주기 타임스탬프.
    pub timestamp_us: u64,
    /// 모든 노드에 걸쳐 융합된 진폭 벡터 (어텐션 가중 평균).
    /// 길이 = 서브캐리어 수.
    pub fused_amplitude: Vec<f32>,
    /// 모든 노드에 걸쳐 융합된 위상 벡터.
    /// 길이 = 서브캐리어 수.
    pub fused_phase: Vec<f32>,
    /// 노드별 멀티밴드 프레임 (기하학적 계산을 위해 보존됨).
    pub node_frames: Vec<MultiBandCsiFrame>,
    /// 배포 설정에서 얻은 미터 단위의 노이 위치 (x, y, z).
    pub node_positions: Vec<[f32; 3]>,
    /// 이 프레임에 기여한 활성 노드 수.
    pub active_nodes: usize,
    /// 노드 간 가간섭성(coherence) 점수 (0.0-1.0). 높을수록 여러 관측점 간의 
    /// 의견 일치도가 높음을 의미하며, 강력한 신체 반사 신호를 나타냅니다.
    pub cross_node_coherence: f32,
}

/// 멀티스테틱 퓨전 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct MultistaticConfig {
    /// 한 주기 내의 노드 간 최대 타임스탬프 분산 (마이크로초).
    /// 기본값: 5000 us (5 ms), 50 ms TDMA 주기 내에 충분히 들어오는 값입니다.
    pub guard_interval_us: u64,
    /// 멀티스테틱 모드를 위한 최소 노드 수.
    /// 사용 가능한 노드가 이보다 적으면 단일 노드 모드로 폴백합니다.
    pub min_nodes: usize,
    /// 노드 간 가중치 부여를 위한 어텐션 온도(temperature).
    /// 온도가 낮을수록 어텐션이 날카로워집니다 (소수의 노드가 지배함).
    pub attention_temperature: f32,
    /// min-cut을 이용한 인원 분리 활성화 여부.
    pub enable_person_separation: bool,
}

impl Default for MultistaticConfig {
    fn default() -> Self {
        Self {
            guard_interval_us: 5000,
            min_nodes: 2,
            attention_temperature: 1.0,
            enable_person_separation: true,
        }
    }
}

/// 멀티스테틱 프레임 퓨저(Fuser).
///
/// 노드별 멀티밴드 프레임을 수집하고 각 TDMA 주기마다 
/// 하나의 융합된 센싱 프레임을 생성합니다.
#[derive(Debug)]
pub struct MultistaticFuser {
    config: MultistaticConfig,
    /// 3D 공간에서의 노드 위치 (미터).
    node_positions: Vec<[f32; 3]>,
}

impl MultistaticFuser {
    /// 기본 설정 및 노드 위치 정보 없이 퓨저를 생성합니다.
    pub fn new() -> Self {
        Self {
            config: MultistaticConfig::default(),
            node_positions: Vec::new(),
        }
    }

    /// 사용자 정의 설정을 사용하여 퓨저를 생성합니다.
    pub fn with_config(config: MultistaticConfig) -> Self {
        Self {
            config,
            node_positions: Vec::new(),
        }
    }

    /// 기하학적 다양성 계산을 위해 노드 위치를 설정합니다.
    pub fn set_node_positions(&mut self, positions: Vec<[f32; 3]>) {
        self.node_positions = positions;
    }

    /// 현재 설정된 노드 위치를 반환합니다.
    pub fn node_positions(&self) -> &[[f32; 3]] {
        &self.node_positions
    }

    /// 여러 노드 프레임을 하나의 `FusedSensingFrame`으로 융합합니다.
    ///
    /// 제공된 노드가 하나뿐인 경우 단일 노드 모드(노드 간 어텐션 없음)로 폴백합니다. 
    /// 둘 이상의 노드가 있는 경우 어텐션 가중 퓨전을 적용합니다.
    pub fn fuse(
        &self,
        node_frames: &[MultiBandCsiFrame],
    ) -> std::result::Result<FusedSensingFrame, MultistaticError> {
        if node_frames.is_empty() {
            return Err(MultistaticError::NoFrames);
        }

        // 타임스탬프 분산 검증
        if node_frames.len() > 1 {
            let min_ts = node_frames.iter().map(|f| f.timestamp_us).min().unwrap();
            let max_ts = node_frames.iter().map(|f| f.timestamp_us).max().unwrap();
            let spread = max_ts - min_ts;
            if spread > self.config.guard_interval_us {
                return Err(MultistaticError::TimestampMismatch {
                    spread_us: spread,
                    guard_us: self.config.guard_interval_us,
                });
            }
        }

        // 각 노드의 첫 번째 채널로부터 노드별 진폭 벡터 추출
        let amplitudes: Vec<&[f32]> = node_frames
            .iter()
            .filter_map(|f| f.channel_frames.first().map(|cf| cf.amplitude.as_slice()))
            .collect();

        let phases: Vec<&[f32]> = node_frames
            .iter()
            .filter_map(|f| f.channel_frames.first().map(|cf| cf.phase.as_slice()))
            .collect();

        if amplitudes.is_empty() {
            return Err(MultistaticError::NoFrames);
        }

        // 차원 일관성 검증
        let n_sub = amplitudes[0].len();
        for (i, amp) in amplitudes.iter().enumerate().skip(1) {
            if amp.len() != n_sub {
                return Err(MultistaticError::DimensionMismatch {
                    node_idx: i,
                    expected: n_sub,
                    got: amp.len(),
                });
            }
        }

        let n_nodes = amplitudes.len();
        let (fused_amp, fused_ph, coherence) = if n_nodes == 1 {
            // 단일 노드 폴백
            (
                amplitudes[0].to_vec(),
                phases[0].to_vec(),
                1.0_f32,
            )
        } else {
            // 다중 노드 어텐션 가중 퓨전
            attention_weighted_fusion(&amplitudes, &phases, self.config.attention_temperature)
        };

        // 중앙값(median)으로부터 타임스탬프 도출
        let mut timestamps: Vec<u64> = node_frames.iter().map(|f| f.timestamp_us).collect();
        timestamps.sort_unstable();
        let timestamp_us = timestamps[timestamps.len() / 2];

        // 노드 위치 목록 구축 (알 수 없는 노드는 원점으로 채움)
        let positions: Vec<[f32; 3]> = (0..n_nodes)
            .map(|i| {
                self.node_positions
                    .get(i)
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0])
            })
            .collect();

        Ok(FusedSensingFrame {
            timestamp_us,
            fused_amplitude: fused_amp,
            fused_phase: fused_ph,
            node_frames: node_frames.to_vec(),
            node_positions: positions,
            active_nodes: n_nodes,
            cross_node_coherence: coherence,
        })
    }
}

impl Default for MultistaticFuser {
    fn default() -> Self {
        Self::new()
    }
}

/// 여러 노드의 진폭 및 위상 벡터에 대한 어텐션 가중 퓨전.
///
/// 각 노드의 기여도는 전체 합의(consensus)와의 일치도에 따라 가중치가 부여됩니다.
/// (fused_amplitude, fused_phase, cross_node_coherence)를 반환합니다.
fn attention_weighted_fusion(
    amplitudes: &[&[f32]],
    phases: &[&[f32]],
    temperature: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    let n_nodes = amplitudes.len();
    let n_sub = amplitudes[0].len();

    // 합의 참조값으로 평균 진폭 계산
    let mut mean_amp = vec![0.0_f32; n_sub];
    for amp in amplitudes {
        for (i, &v) in amp.iter().enumerate() {
            mean_amp[i] += v;
        }
    }
    for v in &mut mean_amp {
        *v /= n_nodes as f32;
    }

    // 합의와의 유사도에 기반한 어텐션 가중치 계산
    let mut logits = vec![0.0_f32; n_nodes];
    for (n, amp) in amplitudes.iter().enumerate() {
        let mut dot = 0.0_f32;
        let mut norm_a = 0.0_f32;
        let mut norm_b = 0.0_f32;
        for i in 0..n_sub {
            dot += amp[i] * mean_amp[i];
            norm_a += amp[i] * amp[i];
            norm_b += mean_amp[i] * mean_amp[i];
        }
        let denom = (norm_a * norm_b).sqrt().max(1e-12);
        let similarity = dot / denom;
        logits[n] = similarity / temperature;
    }

    // 수치적으로 안정적인 softmax: exp() 오버플로 방지를 위해 최대값 차감
    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = vec![0.0_f32; n_nodes];
    for (n, &logit) in logits.iter().enumerate() {
        weights[n] = (logit - max_logit).exp();
    }
    let weight_sum: f32 = weights.iter().sum::<f32>().max(1e-12);
    for w in &mut weights {
        *w /= weight_sum;
    }

    // 가중 퓨전 수행
    let mut fused_amp = vec![0.0_f32; n_sub];
    let mut fused_ph_sin = vec![0.0_f32; n_sub];
    let mut fused_ph_cos = vec![0.0_f32; n_sub];

    for (n, (&amp, &ph)) in amplitudes.iter().zip(phases.iter()).enumerate() {
        let w = weights[n];
        for i in 0..n_sub {
            fused_amp[i] += w * amp[i];
            fused_ph_sin[i] += w * ph[i].sin();
            fused_ph_cos[i] += w * ph[i].cos();
        }
    }

    // sin/cos 가중 평균으로부터 위상 복원
    let fused_ph: Vec<f32> = fused_ph_sin
        .iter()
        .zip(fused_ph_cos.iter())
        .map(|(&s, &c)| s.atan2(c))
        .collect();

    // 가간섭성(Coherence) = 가중치 엔트로피 대리 지표: 가중치가 균형 잡힐수록 높음
    let coherence = compute_weight_coherence(&weights);

    (fused_amp, fused_ph, coherence)
}

/// 어텐션 가중치로부터 가간섭성을 계산합니다.
///
/// 모든 가중치가 동일할 때(모든 노드 의견 일치) 1.0을 반환하며, 
/// 단일 노드가 지배적일수록 0.0에 가까워집니다.
fn compute_weight_coherence(weights: &[f32]) -> f32 {
    let n = weights.len() as f32;
    if n <= 1.0 {
        return 1.0;
    }

    // 정규화된 엔트로피: H / log(n)
    let max_entropy = n.ln();
    if max_entropy < 1e-12 {
        return 1.0;
    }

    let entropy: f32 = weights
        .iter()
        .filter(|&&w| w > 1e-12)
        .map(|&w| -w * w.ln())
        .sum();

    (entropy / max_entropy).clamp(0.0, 1.0)
}

/// 노드 위치 집합에 대한 기하학적 다양성 점수를 계산합니다.
///
/// 1.0은 최대 각도 커버리지를 의미하며 [0.0, 1.0] 범위의 값을 반환합니다. 
/// 방 중앙을 기준으로 노드 위치의 각도 범위를 기반으로 합니다.
pub fn geometric_diversity(positions: &[[f32; 3]]) -> f32 {
    if positions.len() < 2 {
        return 0.0;
    }

    // 중심점 계산
    let n = positions.len() as f32;
    let centroid = [
        positions.iter().map(|p| p[0]).sum::<f32>() / n,
        positions.iter().map(|p| p[1]).sum::<f32>() / n,
        positions.iter().map(|p| p[2]).sum::<f32>() / n,
    ];

    // 중심점에서 각 노드로의 각도 계산 (z축 무시, 2D)
    let mut angles: Vec<f32> = positions
        .iter()
        .map(|p| {
            let dx = p[0] - centroid[0];
            let dy = p[1] - centroid[1];
            dy.atan2(dx)
        })
        .collect();

    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // 각도 커버리지: 갭(gap)들의 합, 갭이 균등할수록 다양성이 높음
    let mut max_gap = 0.0_f32;
    for i in 0..angles.len() {
        let next = (i + 1) % angles.len();
        let mut gap = angles[next] - angles[i];
        if gap < 0.0 {
            gap += 2.0 * std::f32::consts::PI;
        }
        max_gap = max_gap.max(gap);
    }

    // 완벽한 커버리지 (N개의 등간격 노드): max_gap = 2*pi/N
    // 최악의 경우 (모두 같은 위치): max_gap = 2*pi
    let ideal_gap = 2.0 * std::f32::consts::PI / positions.len() as f32;
    let diversity = (ideal_gap / max_gap.max(1e-6)).clamp(0.0, 1.0);
    diversity
}

/// 한 사람에게 귀속된 TX-RX 링크들의 클러스터를 나타냅니다.
#[derive(Debug, Clone)]
pub struct PersonCluster {
    /// 클러스터 식별자.
    pub id: usize,
    /// 이 클러스터에 속하는 링크 배열의 인덱스들.
    pub link_indices: Vec<usize>,
    /// 클러스터 내의 평균 상관관계 강도.
    pub intra_correlation: f32,
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn fuse_single_node_fallback() {
        let fuser = MultistaticFuser::new();
        let frames = vec![make_node_frame(0, 1000, 56, 1.0)];
        let fused = fuser.fuse(&frames).unwrap();
        assert_eq!(fused.active_nodes, 1);
        assert_eq!(fused.fused_amplitude.len(), 56);
        assert!((fused.cross_node_coherence - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn fuse_two_identical_nodes() {
        let fuser = MultistaticFuser::new();
        let f0 = make_node_frame(0, 1000, 56, 1.0);
        let f1 = make_node_frame(1, 1001, 56, 1.0);
        let fused = fuser.fuse(&[f0, f1]).unwrap();
        assert_eq!(fused.active_nodes, 2);
        assert_eq!(fused.fused_amplitude.len(), 56);
        // 동일한 노드들 -> 높은 가간섭성
        assert!(fused.cross_node_coherence > 0.5);
    }
...
    #[test]
    fn timestamp_mismatch_error() {
        let config = MultistaticConfig {
            guard_interval_us: 100,
            ..Default::default()
        };
        let fuser = MultistaticFuser::with_config(config);
        let f0 = make_node_frame(0, 0, 56, 1.0);
        let f1 = make_node_frame(1, 200, 56, 1.0);
        assert!(matches!(
            fuser.fuse(&[f0, f1]),
            Err(MultistaticError::TimestampMismatch { .. })
        ));
    }

    #[test]
    fn dimension_mismatch_error() {
        let fuser = MultistaticFuser::new();
        let f0 = make_node_frame(0, 1000, 56, 1.0);
        let f1 = make_node_frame(1, 1001, 30, 1.0);
        assert!(matches!(
            fuser.fuse(&[f0, f1]),
            Err(MultistaticError::DimensionMismatch { .. })
        ));
    }
...
    #[test]
    fn geometric_diversity_single_node() {
        assert_eq!(geometric_diversity(&[[0.0, 0.0, 0.0]]), 0.0);
    }

    #[test]
    fn geometric_diversity_two_opposite() {
        let score = geometric_diversity(&[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        assert!(score > 0.8, "반대편에 위치한 두 노드는 높은 다양성을 가져야 함: {}", score);
    }

    #[test]
    fn geometric_diversity_four_corners() {
        let score = geometric_diversity(&[
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.0, 5.0, 0.0],
            [0.0, 5.0, 0.0],
        ]);
        assert!(score > 0.7, "네 모서리 배치는 좋은 다양성을 가져야 함: {}", score);
    }

    #[test]
    fn weight_coherence_uniform() {
        let weights = vec![0.25, 0.25, 0.25, 0.25];
        let c = compute_weight_coherence(&weights);
        assert!((c - 1.0).abs() < 0.01);
    }

    #[test]
    fn weight_coherence_single_dominant() {
        let weights = vec![0.97, 0.01, 0.01, 0.01];
        let c = compute_weight_coherence(&weights);
        assert!(c < 0.3, "단일 노드가 지배적인 경우 낮은 가간섭성을 가져야 함: {}", c);
    }
...
}
