//! 지속적인 전자기 세계 모델을 위한 필드 정규 모드(Field Normal Mode) 계산 모듈.
//!
//! 방의 전자기적 고유 구조는 모든 고급 센싱 단계의 기초를 형성합니다. 
//! 사람이 없는 기간 동안 시스템은 SVD 분해를 통해 베이스라인을 학습합니다. 
//! 실행 시점의 관측 데이터는 환경적 드리프트(고유 모드로 투영됨)와 
//! 신체에 의한 섭동(잔차, residual)으로 분해됩니다.
//!
//! # 알고리즘
//! 1. 빈 방 캘리브레이션 동안 CSI 수집 (20 Hz 기준 10분 이상 권장)
//! 2. 링크별 베이스라인 평균 계산 (Welford 온라인 누산기 사용)
//! 3. 공분산 행렬의 SVD 분해를 통해 환경적 모드 추출
//! 4. 실행 시: 관측값에서 베이스라인을 빼고 상위 K개 모드를 투영하여 제거한 뒤 잔차 유지
//!
//! # 참고 문헌
//! - Welford, B.P. (1962). "Note on a Method for Calculating Corrected Sums
//!   of Squares and Products." Technometrics.
//! - ADR-030: RuvSense 지속적 필드 모델

use ndarray::Array2;
#[cfg(feature = "eigenvalue")]
use ndarray_linalg::Eigh;
#[cfg(feature = "eigenvalue")]
use ndarray_linalg::UPLO;

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 필드 모델 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum FieldModelError {
    /// 충분한 캘리브레이션 프레임이 수집되지 않음.
    #[error("캘리브레이션 프레임 부족: {needed}개 필요, {got}개 보유")]
    InsufficientCalibration { needed: usize, got: usize },

    /// 관측값과 베이스라인 간의 차원 불일치.
    #[error("차원 불일치: 베이스라인은 {expected}개 서브캐리어이나, 관측값은 {got}개임")]
    DimensionMismatch { expected: usize, got: usize },

    /// SVD 계산 실패.
    #[error("SVD 계산 실패: {0}")]
    SvdFailed(String),

    /// 필드 모델에 설정된 링크가 없음.
    #[error("설정된 링크가 없습니다")]
    NoLinks,

    /// 베이스라인 만료로 재캘리브레이션 필요.
    #[error("베이스라인 만료: {elapsed_s:.1}초 전 캘리브레이션됨, 최대 허용 시간 {max_s:.1}초")]
    BaselineExpired { elapsed_s: f64, max_s: f64 },

    /// 유효하지 않은 설정 파라미터.
    #[error("유효하지 않은 설정: {0}")]
    InvalidConfig(String),

    /// 모델이 아직 캘리브레이션되지 않음.
    #[error("필드 모델이 캘리브레이션되지 않았습니다")]
    NotCalibrated,

    /// 요청된 연산을 위한 데이터 부족.
    #[error("데이터 부족: {need}개 필요, {have}개 보유")]
    InsufficientData { need: usize, have: usize },
}

// ---------------------------------------------------------------------------
// Welford 온라인 통계 (누적을 위해 f64 정밀도 사용)
// ---------------------------------------------------------------------------

/// 실행 평균(running mean)과 분산을 계산하기 위한 Welford 온라인 알고리즘.
///
/// 모든 관측값을 저장하지 않고도 수치적으로 안정적인 증분 통계를 유지합니다. 
/// 실행 시점의 값이 f32이더라도 누적 정밀도를 위해 f64를 사용합니다.
///
/// # 참고 문헌
/// Welford (1962), Knuth TAOCP Vol 2 Section 4.2.2.
#[derive(Debug, Clone)]
pub struct WelfordStats {
    /// 누적된 관측값의 수.
    pub count: u64,
    /// 실행 평균.
    pub mean: f64,
    /// 실행 제곱 편차 합 (M2).
    pub m2: f64,
}

impl WelfordStats {
    /// 새로운 빈 누산기를 생성합니다.
    pub fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// 새로운 관측값을 추가합니다.
    pub fn update(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    /// 모분산 (편향됨). 카운트 < 2인 경우 0.0을 반환합니다.
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.m2 / self.count as f64
        }
    }

    /// 모표준편차.
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// 표본분산 (비편향됨). 카운트 < 2인 경우 0.0을 반환합니다.
    pub fn sample_variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.m2 / (self.count - 1) as f64
        }
    }

    /// 누적된 통계에 대한 값의 z-score를 계산합니다.
    /// 표준편차가 0에 가까우면 0.0을 반환합니다.
    pub fn z_score(&self, value: f64) -> f64 {
        let sd = self.std_dev();
        if sd < 1e-15 {
            0.0
        } else {
            (value - self.mean) / sd
        }
    }

    /// 두 개의 Welford 누산기를 병합합니다 (병렬 Welford).
    pub fn merge(&mut self, other: &WelfordStats) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        let combined_mean = self.mean + delta * (other.count as f64 / total as f64);
        let combined_m2 = self.m2
            + other.m2
            + delta * delta * (self.count as f64 * other.count as f64 / total as f64);
        self.count = total;
        self.mean = combined_mean;
        self.m2 = combined_m2;
    }
}

impl Default for WelfordStats {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// 서브캐리어별 통계를 위한 다변량 Welford
// ---------------------------------------------------------------------------

/// 단일 링크에 대한 서브캐리어별 Welford 누산기.
///
/// 주어진 TX-RX 링크의 각 서브캐리어에 대해 독립적인 실행 평균과 분산을 추적합니다.
#[derive(Debug, Clone)]
pub struct LinkBaselineStats {
    /// 서브캐리어별 누산기 목록.
    pub subcarriers: Vec<WelfordStats>,
}

impl LinkBaselineStats {
    /// `n_subcarriers` 개수만큼의 누산기를 생성합니다.
    pub fn new(n_subcarriers: usize) -> Self {
        Self {
            subcarriers: (0..n_subcarriers).map(|_| WelfordStats::new()).collect(),
        }
    }

    /// 추적 중인 서브캐리어 수를 반환합니다.
    pub fn n_subcarriers(&self) -> usize {
        self.subcarriers.len()
    }

    /// 이 링크에 대한 새로운 CSI 진폭 관측값으로 업데이트합니다.
    /// `amplitudes` 길이는 `n_subcarriers`와 일치해야 합니다.
    pub fn update(&mut self, amplitudes: &[f64]) -> Result<(), FieldModelError> {
        if amplitudes.len() != self.subcarriers.len() {
            return Err(FieldModelError::DimensionMismatch {
                expected: self.subcarriers.len(),
                got: amplitudes.len(),
            });
        }
        for (stats, &amp) in self.subcarriers.iter_mut().zip(amplitudes.iter()) {
            stats.update(amp);
        }
        Ok(())
    }

    /// 베이스라인 평균 벡터를 추출합니다.
    pub fn mean_vector(&self) -> Vec<f64> {
        self.subcarriers.iter().map(|s| s.mean).collect()
    }

    /// 분산 벡터를 추출합니다.
    pub fn variance_vector(&self) -> Vec<f64> {
        self.subcarriers.iter().map(|s| s.variance()).collect()
    }

    /// 누적된 관측값의 수를 반환합니다.
    pub fn observation_count(&self) -> u64 {
        self.subcarriers.first().map_or(0, |s| s.count)
    }
}

// ---------------------------------------------------------------------------
// 필드 정규 모드 (Field Normal Mode)
// ---------------------------------------------------------------------------

/// 필드 모델 캘리브레이션 및 런타임을 위한 설정 구조체.
#[derive(Debug, Clone)]
pub struct FieldModelConfig {
    /// 메시 네트워크 내의 링크 수.
    pub n_links: usize,
    /// 링크당 서브캐리어 수.
    pub n_subcarriers: usize,
    /// 유지할 환경적 모드의 수 (K). 최대 5개.
    pub n_modes: usize,
    /// 베이스라인이 유효해지기 위한 최소 캘리브레이션 프레임 수 (20 Hz 기준 10분 = 12000).
    pub min_calibration_frames: usize,
    /// 베이스라인 만료 시간 (초 단위, 기본값 86400 = 24시간).
    pub baseline_expiry_s: f64,
}

impl Default for FieldModelConfig {
    fn default() -> Self {
        Self {
            n_links: 6,
            n_subcarriers: 56,
            n_modes: 3,
            min_calibration_frames: 12_000,
            baseline_expiry_s: 86_400.0,
        }
    }
}

/// 방의 전자기적 고유 구조 정보.
///
/// 빈 방 캘리브레이션 동안 수집된 CSI 진폭의 공분산에 대한 SVD를 통해 학습됩니다. 
/// 상위 K개 모드는 환경적 변화(온도, 습도, 시간대별 효과)를 포착합니다.
#[derive(Debug, Clone)]
pub struct FieldNormalMode {
    /// 링크별 베이스라인 평균: `[링크 수][서브캐리어 수]`.
    pub baseline: Vec<Vec<f64>>,
    /// 환경적 고유 모드: `[모드 수][서브캐리어 수]`.
    /// 각 모드는 서브캐리어 공간에서의 정규직교(orthonormal) 벡터입니다.
    pub environmental_modes: Vec<Vec<f64>>,
    /// 고유값(모드 에너지), 내림차순 정렬됨.
    pub mode_energies: Vec<f64>,
    /// 유지된 모드들에 의해 설명되는 총 분산의 비율.
    pub variance_explained: f64,
    /// 캘리브레이션이 완료된 시점의 타임스탬프 (마이크로초).
    pub calibrated_at_us: u64,
    /// 캘리브레이션 시점의 메시 기하학적 구조 해시값.
    pub geometry_hash: u64,
    /// Marcenko-Pastur 임계값 이상의 베이스라인 고유값 수 (빈 방 기준).
    pub baseline_eigenvalue_count: usize,
}

/// CSI 관측값으로부터 추출된 신체에 의한 섭동(perturbation).
///
/// 베이스라인을 빼고 환경적 모드를 투영하여 제거한 뒤 남은 잔차는 
/// 방 안의 사람들에 의해 발생하는 구조화된 변화를 포착합니다.
#[derive(Debug, Clone)]
pub struct BodyPerturbation {
    /// 링크별 잔차 진폭: `[링크 수][서브캐리어 수]`.
    pub residuals: Vec<Vec<f64>>,
    /// 링크별 섭동 에너지 (잔차의 L2 노름).
    pub energies: Vec<f64>,
    /// 모든 링크에 걸친 총 섭동 에너지.
    pub total_energy: f64,
    /// 링크별 환경적 투영 크기.
    pub environmental_projections: Vec<f64>,
}

/// 필드 모델의 캘리브레이션 상태.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationStatus {
    /// 캘리브레이션 데이터가 아직 없음.
    Uncalibrated,
    /// 캘리브레이션 프레임 수집 중.
    Collecting,
    /// 캘리브레이션이 완료되었으며 최신 상태임.
    Fresh,
    /// 만료 시간의 절반 이상이 경과한 상태.
    Stale,
    /// 캘리브레이션이 만료됨.
    Expired,
}

/// 단일 공간에 대한 지속적 필드 모델.
///
/// 캘리브레이션 동안 링크별 Welford 통계를 유지하고, SVD를 계산하여 
/// 환경적 모드를 추출합니다. 실행 시점에는 관측값을 환경적 드리프트와 
/// 신체 섭동으로 분해합니다.
#[derive(Debug)]
pub struct FieldModel {
    config: FieldModelConfig,
    /// 링크별 캘리브레이션 통계.
    link_stats: Vec<LinkBaselineStats>,
    /// 계산된 필드 정규 모드 (캘리브레이션 완료 전까지 None).
    modes: Option<FieldNormalMode>,
    /// 현재 캘리브레이션 상태.
    status: CalibrationStatus,
    /// 마지막 캘리브레이션 완료 시점 (마이크로초).
    last_calibration_us: u64,
    /// 전체 공분산 SVD를 위한 실행 외적 합: [n_sub x n_sub].
    covariance_sum: Option<Array2<f64>>,
    /// covariance_sum에 누적된 프레임 수.
    covariance_count: u64,
}

/// 전체 공분산 SVD를 사용할 수 없을 때를 위한 대각 분산(diagonal variance) 폴백.
///
/// `(mode_energies, environmental_modes, baseline_eigenvalue_count)`를 반환합니다.
fn diagonal_fallback(
    link_stats: &[LinkBaselineStats],
    n_sc: usize,
    n_modes: usize,
) -> (Vec<f64>, Vec<Vec<f64>>, usize) {
    // 링크 전반의 평균 분산 (대각 근사)
    let mut avg_variance = vec![0.0_f64; n_sc];
    for ls in link_stats {
        let var = ls.variance_vector();
        for (i, v) in var.iter().enumerate() {
            avg_variance[i] += v;
        }
    }
    let n_links_f = link_stats.len() as f64;
    if n_links_f > 0.0 {
        for v in avg_variance.iter_mut() {
            *v /= n_links_f;
        }
    }

    // 상위 K개 모드를 선택하기 위해 서브캐리어 인덱스를 분산 내림차순으로 정렬
    let mut indices: Vec<usize> = (0..n_sc).collect();
    indices.sort_by(|&a, &b| {
        avg_variance[b]
            .partial_cmp(&avg_variance[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut environmental_modes = Vec::with_capacity(n_modes);
    let mut mode_energies = Vec::with_capacity(n_modes);

    for k in 0..n_modes.min(n_sc) {
        let idx = indices[k];
        let mut mode = vec![0.0_f64; n_sc];
        mode[idx] = 1.0;
        mode_energies.push(avg_variance[idx]);
        environmental_modes.push(mode);
    }

    // 대각 폴백의 경우, 분산으로부터 베이스라인 고유값 수를 추정
    let total_var: f64 = avg_variance.iter().sum();
    let mean_var = if n_sc > 0 { total_var / n_sc as f64 } else { 0.0 };
    let baseline_count = avg_variance.iter().filter(|&&v| v > mean_var * 2.0).count();

    (mode_energies, environmental_modes, baseline_count)
}

impl FieldModel {
    /// 주어진 설정으로 새로운 필드 모델을 생성합니다.
    pub fn new(config: FieldModelConfig) -> Result<Self, FieldModelError> {
        if config.n_links == 0 {
            return Err(FieldModelError::NoLinks);
        }
        if config.n_modes > 5 {
            return Err(FieldModelError::InvalidConfig(
                "과적합 방지를 위해 n_modes는 5 이하여야 합니다".into(),
            ));
        }
        if config.n_subcarriers == 0 {
            return Err(FieldModelError::InvalidConfig(
                "n_subcarriers는 0보다 커야 합니다".into(),
            ));
        }

        let link_stats = (0..config.n_links)
            .map(|_| LinkBaselineStats::new(config.n_subcarriers))
            .collect();

        Ok(Self {
            config,
            link_stats,
            modes: None,
            status: CalibrationStatus::Uncalibrated,
            last_calibration_us: 0,
            covariance_sum: None,
            covariance_count: 0,
        })
    }

    /// 현재 캘리브레이션 상태를 반환합니다.
    pub fn status(&self) -> CalibrationStatus {
        self.status
    }

    /// 사용 가능한 경우 계산된 필드 정규 모드에 접근합니다.
    pub fn modes(&self) -> Option<&FieldNormalMode> {
        self.modes.as_ref()
    }

    /// 지금까지 수집된 캘리브레이션 프레임 수를 반환합니다.
    pub fn calibration_frame_count(&self) -> u64 {
        self.link_stats
            .first()
            .map_or(0, |ls| ls.observation_count())
    }

    /// 캘리브레이션 프레임을 입력합니다 (사람이 없는 상태에서 링크당 하나의 CSI 관측값).
    ///
    /// `observations`는 `[링크 수][서브캐리어 수]` 형태의 진폭 데이터입니다.
    pub fn feed_calibration(&mut self, observations: &[Vec<f64>]) -> Result<(), FieldModelError> {
        if observations.len() != self.config.n_links {
            return Err(FieldModelError::DimensionMismatch {
                expected: self.config.n_links,
                got: observations.len(),
            });
        }
        for (link_stat, obs) in self.link_stats.iter_mut().zip(observations.iter()) {
            link_stat.update(obs)?;
        }
        if self.status == CalibrationStatus::Uncalibrated {
            self.status = CalibrationStatus::Collecting;
        }

        // SVD 공분산을 위해 원시 외적(outer product) 합을 누적합니다.
        // (편향 방지를 위해 평균 차감은 finalize_calibration 단계로 유보함)
        // 링크 전반의 평균을 내므로 covariance_count는 링크가 아닌 프레임을 추적합니다.
        let n = self.config.n_subcarriers;
        let cov = self.covariance_sum.get_or_insert_with(|| Array2::zeros((n, n)));
        for obs in observations {
            if obs.len() >= n {
                // Rank-1 업데이트: cov += obs * obs^T (정규화 전 원시 데이터)
                for i in 0..n {
                    for j in i..n {
                        let val = obs[i] * obs[j];
                        cov[[i, j]] += val;
                        if i != j {
                            cov[[j, i]] += val;
                        }
                    }
                }
            }
        }
        // 정확한 MP 비율 계산을 위해 프레임당 한 번씩 카운트
        self.covariance_count += 1;

        Ok(())
    }

    /// 캘리브레이션을 완료합니다: SVD를 계산하여 환경적 모드를 추출합니다.
    ///
    /// 최소 `min_calibration_frames` 이상의 관측값이 필요합니다.
    /// `timestamp_us`는 현재 마이크로초 타임스탬프입니다.
    /// `geometry_hash`는 캘리브레이션 시점의 메시 기하학적 구조를 식별합니다.
    pub fn finalize_calibration(
        &mut self,
        timestamp_us: u64,
        geometry_hash: u64,
    ) -> Result<&FieldNormalMode, FieldModelError> {
        let count = self.calibration_frame_count();
        if count < self.config.min_calibration_frames as u64 {
            return Err(FieldModelError::InsufficientCalibration {
                needed: self.config.min_calibration_frames,
                got: count as usize,
            });
        }

        let n_sc = self.config.n_subcarriers;
        let n_modes = self.config.n_modes.min(n_sc);

        // 링크별 베이스라인 수집
        let baseline: Vec<Vec<f64>> = self.link_stats.iter().map(|ls| ls.mean_vector()).collect();

        // --- 고유값 분해 (실패 시 대각 폴백 사용) ---
        let (mode_energies, environmental_modes, baseline_eig_count) =
            if let Some(ref cov_sum) = self.covariance_sum {
                if self.covariance_count > 1 {
                    // 원시 외적 합으로부터 표본 공분산을 계산합니다:
                    //   cov = (sum_xx / N - mean * mean^T) * N / (N-1)
                    // 여기서 sum_xx는 모든 링크에 대해 프레임당 누적된 obs * obs^T입니다.
                    // 중심화(centering)를 위해 링크별 평균들의 평균을 사용합니다.
                    let n_frames = self.covariance_count as f64;
                    let n_links = self.config.n_links as f64;
                    // 모든 링크에 대한 평균의 평균 계산
                    let mut avg_mean = vec![0.0f64; n_sc];
                    for ls in &self.link_stats {
                        let m = ls.mean_vector();
                        for i in 0..n_sc { avg_mean[i] += m[i]; }
                    }
                    for i in 0..n_sc { avg_mean[i] /= n_links; }
                    // cov = sum_xx / (N * n_links) - mean * mean^T 이후 Bessel 보정 적용
                    let total_obs = n_frames * n_links;
                    let mut covariance = cov_sum / total_obs;
                    for i in 0..n_sc {
                        for j in 0..n_sc {
                            covariance[[i, j]] -= avg_mean[i] * avg_mean[j];
                        }
                    }
                    // Bessel 보정: total_obs / (total_obs - 1) 곱함
                    let bessel = total_obs / (total_obs - 1.0);
                    covariance *= bessel;

                    // 대칭 고유값 분해 (eigenvalue 기능 또는 BLAS 필요)
                    #[cfg(feature = "eigenvalue")]
                    match covariance.eigh(UPLO::Upper) {
                        Ok((eigenvalues, eigenvectors)) => {
                            // ndarray-linalg의 고유값은 오름차순이므로 내림차순으로 변경
                            let len = eigenvalues.len();
                            let mut sorted_indices: Vec<usize> = (0..len).collect();
                            sorted_indices.sort_by(|&a, &b| {
                                eigenvalues[b]
                                    .partial_cmp(&eigenvalues[a])
                                    .unwrap_or(std::cmp::Ordering::Equal)
                            });

                            // 상위 n_modes 추출
                            let modes: Vec<Vec<f64>> = sorted_indices
                                .iter()
                                .take(n_modes)
                                .map(|&idx| eigenvectors.column(idx).to_vec())
                                .collect();
                            let energies: Vec<f64> = sorted_indices
                                .iter()
                                .take(n_modes)
                                .map(|&idx| eigenvalues[idx].max(0.0))
                                .collect();

                            // Marcenko-Pastur 노이즈 추정: 하위 절반 중 양수인 고유값들의 중앙값.
                            // rank-deficient 행렬(p > n 인 경우)의 0값은 제외.
                            let noise_var = {
                                let mut positive: Vec<f64> = eigenvalues
                                    .iter().copied().filter(|&e| e > 1e-10).collect();
                                positive.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                                if positive.len() >= 4 {
                                    let half = positive.len() / 2;
                                    positive[..half].iter().sum::<f64>() / half as f64
                                } else if !positive.is_empty() {
                                    positive[0]
                                } else {
                                    1e-10
                                }
                            };
                            // MP 비율: p/n (여기서 n은 총 관측 횟수 = 프레임 수 * 링크 수)
                            let total_obs_mp = self.covariance_count as f64 * self.config.n_links as f64;
                            let ratio = n_sc as f64 / total_obs_mp;
                            let mp_threshold = noise_var * (1.0 + ratio.sqrt()).powi(2);
                            let baseline_count = eigenvalues
                                .iter()
                                .filter(|&&ev| ev > mp_threshold)
                                .count();

                            (energies, modes, baseline_count)
                        }
                        Err(_) => {
                            // SVD 실패 시 대각 근사 폴백 사용
                            diagonal_fallback(&self.link_stats, n_sc, n_modes)
                        }
                    }
                    #[cfg(not(feature = "eigenvalue"))]
                    { diagonal_fallback(&self.link_stats, n_sc, n_modes) }
                } else {
                    diagonal_fallback(&self.link_stats, n_sc, n_modes)
                }
            } else {
                diagonal_fallback(&self.link_stats, n_sc, n_modes)
            };

        // 설명된 분산(variance explained) 계산.
        // 총 분산 = centered_covariance의 대각 합(trace) = 모든 고유값의 합.
        let total_energy: f64 = mode_energies.iter().sum();
        let total_variance = if let Some(ref cov_sum) = self.covariance_sum {
            if self.covariance_count > 1 {
                let n_links_f = self.config.n_links as f64;
                let total_obs = self.covariance_count as f64 * n_links_f;
                // 중심화된 대각 합: E[x^2] - E[x]^2 에 Bessel 보정 적용
                let mut avg_mean = vec![0.0f64; n_sc];
                for ls in &self.link_stats {
                    let m = ls.mean_vector();
                    for i in 0..n_sc { avg_mean[i] += m[i]; }
                }
                for i in 0..n_sc { avg_mean[i] /= n_links_f; }
                let raw_trace: f64 = (0..n_sc).map(|i| cov_sum[[i, i]] / total_obs).sum();
                let mean_sq: f64 = avg_mean.iter().map(|m| m * m).sum();
                (raw_trace - mean_sq).max(0.0) * total_obs / (total_obs - 1.0)
            } else {
                total_energy
            }
        } else {
            total_energy
        };
        let variance_explained = if total_variance > 1e-15 {
            total_energy / total_variance
        } else {
            0.0
        };

        let field_mode = FieldNormalMode {
            baseline,
            environmental_modes,
            mode_energies,
            variance_explained,
            calibrated_at_us: timestamp_us,
            geometry_hash,
            baseline_eigenvalue_count: baseline_eig_count,
        };

        self.modes = Some(field_mode);
        self.status = CalibrationStatus::Fresh;
        self.last_calibration_us = timestamp_us;

        Ok(self.modes.as_ref().unwrap())
    }

    /// 런타임 관측값으로부터 신체 섭동을 추출합니다.
    ///
    /// 베이스라인을 빼고, 환경적 모드 성분을 투영하여 제거한 뒤 잔차를 반환합니다.
    /// `observations`는 `[링크 수][서브캐리어 수]` 진폭 데이터입니다.
    pub fn extract_perturbation(
        &self,
        observations: &[Vec<f64>],
    ) -> Result<BodyPerturbation, FieldModelError> {
        let modes = self
            .modes
            .as_ref()
            .ok_or(FieldModelError::InsufficientCalibration {
                needed: self.config.min_calibration_frames,
                got: 0,
            })?;

        if observations.len() != self.config.n_links {
            return Err(FieldModelError::DimensionMismatch {
                expected: self.config.n_links,
                got: observations.len(),
            });
        }

        let n_sc = self.config.n_subcarriers;
        let mut residuals = Vec::with_capacity(self.config.n_links);
        let mut energies = Vec::with_capacity(self.config.n_links);
        let mut environmental_projections = Vec::with_capacity(self.config.n_links);

        for (link_idx, obs) in observations.iter().enumerate() {
            if obs.len() != n_sc {
                return Err(FieldModelError::DimensionMismatch {
                    expected: n_sc,
                    got: obs.len(),
                });
            }

            // 단계 1: 베이스라인 차감
            let mut residual = vec![0.0_f64; n_sc];
            for i in 0..n_sc {
                residual[i] = obs[i] - modes.baseline[link_idx][i];
            }

            // 단계 2: 환경적 모드 투영 제거
            let mut env_proj_magnitude = 0.0_f64;
            for mode in &modes.environmental_modes {
                // 잔차와 모드의 내적 계산
                let projection: f64 = residual.iter().zip(mode.iter()).map(|(r, m)| r * m).sum();
                env_proj_magnitude += projection.abs();

                // 투영 성분 제거
                for i in 0..n_sc {
                    residual[i] -= projection * mode[i];
                }
            }

            // 단계 3: 에너지(L2 노름) 계산
            let energy: f64 = residual.iter().map(|r| r * r).sum::<f64>().sqrt();

            environmental_projections.push(env_proj_magnitude);
            energies.push(energy);
            residuals.push(residual);
        }

        let total_energy: f64 = energies.iter().sum();

        Ok(BodyPerturbation {
            residuals,
            energies,
            total_energy,
            environmental_projections,
        })
    }

    /// 최근 CSI 프레임들의 고유값 분석을 통해 방의 점유자 수를 추정합니다.
    ///
    /// `recent_frames`: 진폭 벡터들의 슬라이딩 윈도우 (20 Hz 기준 약 2.5초 분량인 50 프레임 권장). 
    /// 추정된 인원수를 반환합니다 (0 = 빈 방).
    ///
    /// `eigenvalue` 기능(BLAS)이 필요합니다. 해당 기능이 비활성화된 경우 `NotCalibrated`를 반환합니다.
    #[cfg(feature = "eigenvalue")]
    pub fn estimate_occupancy(&self, recent_frames: &[Vec<f64>]) -> Result<usize, FieldModelError> {
        let modes = self.modes.as_ref().ok_or(FieldModelError::NotCalibrated)?;

        let n = self.config.n_subcarriers;
        if recent_frames.len() < 10 {
            return Err(FieldModelError::InsufficientData {
                need: 10,
                have: recent_frames.len(),
            });
        }

        // 최근 프레임들로부터 공분산 행렬 구축
        let mut mean = vec![0.0f64; n];
        let mut count = 0usize;
        for frame in recent_frames {
            if frame.len() >= n {
                for i in 0..n {
                    mean[i] += frame[i];
                }
                count += 1;
            }
        }
        if count < 2 {
            return Ok(0);
        }
        for m in &mut mean {
            *m /= count as f64;
        }

        let mut cov = Array2::<f64>::zeros((n, n));
        for frame in recent_frames {
            if frame.len() >= n {
                for i in 0..n {
                    let ci = frame[i] - mean[i];
                    for j in i..n {
                        let val = ci * (frame[j] - mean[j]);
                        cov[[i, j]] += val;
                        if i != j {
                            cov[[j, i]] += val;
                        }
                    }
                }
            }
        }
        let scale = 1.0 / (count as f64 - 1.0);
        cov *= scale;

        // 고유값 분해 수행
        let eigenvalues = match cov.eigh(UPLO::Upper) {
            Ok((evals, _)) => evals,
            Err(_) => return Ok(0), // 분해 실패 시 추정 불가
        };

        // Marcenko-Pastur 노이즈 추정: 하위 절반 중 양수인 고유값들의 중앙값 사용.
        // n_subcarriers > n_frames 인 경우(예: 56 서브캐리어 / 50 프레임) 흔히 발생하는 
        // rank-deficient 행렬의 0값은 제외함.
        let noise_var = {
            let mut positive: Vec<f64> = eigenvalues.iter()
                .copied()
                .filter(|&e| e > 1e-10)
                .collect();
            positive.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if positive.len() >= 4 {
                let half = positive.len() / 2;
                positive[..half].iter().sum::<f64>() / half as f64
            } else if !positive.is_empty() {
                positive[0]
            } else {
                return Ok(0); // 모든 고유값이 0인 경우 추정 불가
            }
        };
        let ratio = n as f64 / count as f64;
        let mp_threshold = noise_var * (1.0 + ratio.sqrt()).powi(2);

        let significant = eigenvalues.iter().filter(|&&ev| ev > mp_threshold).count();
        let occupancy = significant.saturating_sub(modes.baseline_eigenvalue_count);

        Ok(occupancy.min(10)) // 최대 10명으로 제한
    }

    /// 고유값 기능이 비활성화된 경우의 스텁 — 항상 NotCalibrated 에러 반환.
    #[cfg(not(feature = "eigenvalue"))]
    pub fn estimate_occupancy(&self, _recent_frames: &[Vec<f64>]) -> Result<usize, FieldModelError> {
        Err(FieldModelError::NotCalibrated)
    }

    /// 타임스탬프를 기준으로 캘리브레이션의 최신 상태 여부를 확인합니다.
    pub fn check_freshness(&self, current_us: u64) -> CalibrationStatus {
        if self.modes.is_none() {
            return CalibrationStatus::Uncalibrated;
        }
        let elapsed_s = current_us.saturating_sub(self.last_calibration_us) as f64 / 1_000_000.0;
        if elapsed_s > self.config.baseline_expiry_s {
            CalibrationStatus::Expired
        } else if elapsed_s > self.config.baseline_expiry_s * 0.5 {
            CalibrationStatus::Stale
        } else {
            CalibrationStatus::Fresh
        }
    }

    /// 캘리브레이션을 초기화하고 다시 수집을 시작합니다.
    pub fn reset_calibration(&mut self) {
        self.link_stats = (0..self.config.n_links)
            .map(|_| LinkBaselineStats::new(self.config.n_subcarriers))
            .collect();
        self.modes = None;
        self.status = CalibrationStatus::Uncalibrated;
        self.covariance_sum = None;
        self.covariance_count = 0;
    }
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_welford_basic() {
        let mut w = WelfordStats::new();
        for v in &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            w.update(*v);
        }
        assert!((w.mean - 5.0).abs() < 1e-10);
        assert!((w.variance() - 4.0).abs() < 1e-10);
        assert_eq!(w.count, 8);
    }

    #[test]
    fn test_welford_z_score() {
        let mut w = WelfordStats::new();
        for v in 0..100 {
            w.update(v as f64);
        }
        let z = w.z_score(w.mean);
        assert!(z.abs() < 1e-10, "평균의 z-score는 0이어야 함");
    }
...
    #[test]
    fn test_calibration_insufficient_frames() {
        let config = make_config(2, 4, 100);
        let mut model = FieldModel::new(config).unwrap();

        for i in 0..5 {
            let obs = make_observations(2, 4, 1.0 + 0.01 * i as f64);
            model.feed_calibration(&obs).unwrap();
        }

        assert!(matches!(
            model.finalize_calibration(1_000_000, 0),
            Err(FieldModelError::InsufficientCalibration { .. })
        ));
    }

    #[test]
    fn test_perturbation_extraction() {
        // 8개의 서브캐리어와 2개의 모드만 사용하여, 대부분의 서브캐리어가 
        // 환경적 모드에 잡히지 않도록 함으로써 신체 섭동이 잔차에 나타나게 함.
        let config = FieldModelConfig {
            n_links: 2,
            n_subcarriers: 8,
            n_modes: 2,
            min_calibration_frames: 5,
            baseline_expiry_s: 86_400.0,
        };
        let mut model = FieldModel::new(config).unwrap();

        // 서브캐리어 0과 1에만 드리프트가 있는 상태로 캘리브레이션
        for i in 0..10 {
            let obs = vec![
                vec![1.0 + 0.5 * i as f64, 2.0 + 0.3 * i as f64, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                vec![1.1 + 0.5 * i as f64, 2.1 + 0.3 * i as f64, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1],
            ];
            model.feed_calibration(&obs).unwrap();
        }
        model.finalize_calibration(1_000_000, 0).unwrap();

        // 환경 모드가 아닌 서브캐리어 5에 큰 섭동을 주고 관측
        let mean_0 = 1.0 + 0.5 * 4.5; // 중간 지점 평균
        let mean_1 = 2.0 + 0.3 * 4.5;
        let mut perturbed = vec![
            vec![mean_0, mean_1, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![mean_0 + 0.1, mean_1 + 0.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1],
        ];
        perturbed[0][5] += 10.0; // 링크 0, 서브캐리어 5에 큰 섭동 발생

        let perturbation = model.extract_perturbation(&perturbed).unwrap();
        assert!(
            perturbation.total_energy > 0.0,
            "비환경적 모드 서브캐리어의 섭동이 감지되어야 함, 실제값: {}",
            perturbation.total_energy
        );
        assert!(perturbation.energies[0] > perturbation.energies[1]);
    }

    #[test]
    fn test_perturbation_baseline_observation_same() {
        let config = make_config(2, 4, 5);
        let mut model = FieldModel::new(config).unwrap();

        let obs = make_observations(2, 4, 1.0);
        for _ in 0..5 {
            model.feed_calibration(&obs).unwrap();
        }
        model.finalize_calibration(1_000_000, 0).unwrap();

        let perturbation = model.extract_perturbation(&obs).unwrap();
        assert!(
            perturbation.total_energy < 0.01,
            "베이스라인과 동일한 관측치는 0에 가까운 섭동을 생성해야 함"
        );
    }
...
    #[test]
    fn test_calibration_freshness() {
        let config = make_config(2, 4, 5);
        let mut model = FieldModel::new(config).unwrap();

        let obs = make_observations(2, 4, 1.0);
        for _ in 0..5 {
            model.feed_calibration(&obs).unwrap();
        }
        model.finalize_calibration(0, 0).unwrap();

        assert_eq!(model.check_freshness(0), CalibrationStatus::Fresh);
        // 12시간 후: 여전히 Fresh
        let twelve_hours_us = 12 * 3600 * 1_000_000;
        assert_eq!(
            model.check_freshness(twelve_hours_us),
            CalibrationStatus::Fresh
        );
        // 13시간 후: Stale (만료 시간 24시간의 50% 초과)
        let thirteen_hours_us = 13 * 3600 * 1_000_000;
        assert_eq!(
            model.check_freshness(thirteen_hours_us),
            CalibrationStatus::Stale
        );
        // 25시간 후: Expired
        let twentyfive_hours_us = 25 * 3600 * 1_000_000;
        assert_eq!(
            model.check_freshness(twentyfive_hours_us),
            CalibrationStatus::Expired
        );
    }
...
    #[test]
    fn test_covariance_accumulation() {
...
        let cov = model.covariance_sum.as_ref().unwrap();
        assert_eq!(cov.shape(), &[4, 4]);
        // 대각 성분은 0 이상이어야 함 (제곱합)
        for i in 0..4 {
            assert!(cov[[i, i]] >= 0.0, "대각 공분산 성분은 0 이상이어야 함");
        }
        // 행렬은 대칭이어야 함
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (cov[[i, j]] - cov[[j, i]]).abs() < 1e-10,
                    "공분산 행렬은 대칭이어야 함"
                );
            }
        }
    }

    #[test]
    fn test_svd_finalize_produces_orthonormal_modes() {
...
        let modes = model.modes().unwrap();
        // 각 모드는 대략 단위 길이를 가져야 함
        for (k, mode) in modes.environmental_modes.iter().enumerate() {
            let norm: f64 = mode.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(
                (norm - 1.0).abs() < 0.01,
                "모드 {}의 노름이 {}임 (1.0 예상)",
                k,
                norm
            );
        }
        // 모드들은 서로 대략 수직(orthogonal)이어야 함
        for i in 0..modes.environmental_modes.len() {
            for j in (i + 1)..modes.environmental_modes.len() {
                let dot: f64 = modes.environmental_modes[i]
                    .iter()
                    .zip(modes.environmental_modes[j].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    dot.abs() < 0.05,
                    "모드 {}와 {}의 내적이 {}임 (0 예상)",
                    i,
                    j,
                    dot
                );
            }
        }
    }

    #[test]
    fn test_estimate_occupancy_noise_only() {
...
        let occupancy = model.estimate_occupancy(&frames).unwrap();
        assert_eq!(occupancy, 0, "노이즈만 있는 프레임은 0명의 점유를 반환해야 함");
    }

    #[test]
    fn test_environmental_projection_removes_drift() {
        let config = make_config(1, 4, 10);
        let mut model = FieldModel::new(config).unwrap();

        // 서브캐리어 0에 드리프트가 있는 상태로 캘리브레이션
        for i in 0..10 {
            let obs = vec![vec![
                1.0 + 0.5 * i as f64, // 드리프트 발생
                2.0,
                3.0,
                4.0,
            ]];
            model.feed_calibration(&obs).unwrap();
        }
        model.finalize_calibration(1_000_000, 0).unwrap();

        // 동일한 드리프트 패턴 관측 (사람 없음)
        let obs = vec![vec![1.0 + 0.5 * 5.0, 2.0, 3.0, 4.0]];
        let perturbation = model.extract_perturbation(&obs).unwrap();

        // 서브캐리어 0의 드리프트는 대부분 환경적 모드에 의해 포착되어야 하며,
        // 잔차는 작아야 함.
        assert!(
            perturbation.environmental_projections[0] > 0.0,
            "드리프트가 있는 서브캐리어에 대해 환경적 투영이 0이 아니어야 함"
        );
    }
}
