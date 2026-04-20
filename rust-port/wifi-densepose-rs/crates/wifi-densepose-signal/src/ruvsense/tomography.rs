//! 링크 감쇄량을 이용한 개략적 RF 토모그래피 모듈.
//!
//! 링크별 감쇄 측정값을 역전시켜 저해상도 3D 점유 볼륨을 생성합니다. 
//! 각 복셀(Voxel)은 해당 위치를 가로지르는 링크의 수와 해당 링크에서 
//! 관측된 감쇄량에 따라 점유 확률을 할당받습니다.
//!
//! # 알고리즘
//! 1. 모니터링할 볼륨을 커버하는 복셀 그리드 정의
//! 2. 각 링크에 대해, 전파 경로상에 위치한 복셀들을 결정
//! 3. 희소 토모그래피 역행렬 문제 해결: 감쇄량 = sum(복셀_밀도 * 경로_가중치)
//! 4. 희소성(대부분의 복셀은 비어 있음)을 위해 L1 정규화 적용
//!
//! # 참고 문헌
//! - ADR-030 티어 2: 개략적 RF 토모그래피
//! - Wilson & Patwari (2010), "Radio Tomographic Imaging"

// ---------------------------------------------------------------------------
// 에러 타입
// ---------------------------------------------------------------------------

/// 토모그래피 연산 중 발생할 수 있는 에러.
#[derive(Debug, thiserror::Error)]
pub enum TomographyError {
    /// 토모그래피 역전을 위한 링크 수 부족.
    #[error("링크 부족: 최소 {needed}개 필요, {got}개 보유")]
    InsufficientLinks { needed: usize, got: usize },

    /// 그리드 차원 유효하지 않음.
    #[error("유효하지 않은 그리드 차원: {0}")]
    InvalidGrid(String),

    /// 어떤 링크와도 교차하지 않는 복셀 (기하학적 배치 확인 필요).
    #[error("링크와 교차하는 복셀이 없습니다 — 기하학적 배치를 확인하세요")]
    NoIntersections,

    /// 관측 벡터 길이 불일치.
    #[error("관측 데이터 길이 불일치: 예상치는 {expected}개이나, {got}개 보유")]
    ObservationMismatch { expected: usize, got: usize },
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------

/// 복셀 그리드 및 토모그래피 솔버(Solver) 설정을 위한 구조체.
#[derive(Debug, Clone)]
pub struct TomographyConfig {
    /// X축 방향의 복셀 수.
    pub nx: usize,
    /// Y축 방향의 복셀 수.
    pub ny: usize,
    /// Z축 방향의 복셀 수.
    pub nz: usize,
    /// 그리드의 물리적 범위: `[x_min, y_min, z_min, x_max, y_max, z_max]`.
    pub bounds: [f64; 6],
    /// L1 정규화 가중치 (높을수록 더 희소한 결과 생성).
    pub lambda: f64,
    /// 솔버의 최대 반복 횟수.
    pub max_iterations: usize,
    /// 수렴 허용 오차.
    pub tolerance: f64,
    /// 역전을 위해 필요한 최소 링크 수 (기본값 8).
    pub min_links: usize,
}

impl Default for TomographyConfig {
    fn default() -> Self {
        Self {
            nx: 8,
            ny: 8,
            nz: 4,
            bounds: [0.0, 0.0, 0.0, 6.0, 6.0, 3.0],
            lambda: 0.1,
            max_iterations: 100,
            tolerance: 1e-4,
            min_links: 8,
        }
    }
}

// ---------------------------------------------------------------------------
// 기하학 타입
// ---------------------------------------------------------------------------

/// 3D 좌표 위치.
#[derive(Debug, Clone, Copy)]
pub struct Position3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// 송신기와 수신기 사이의 링크.
#[derive(Debug, Clone)]
pub struct LinkGeometry {
    /// 송신기 위치.
    pub tx: Position3D,
    /// 수신기 위치.
    pub rx: Position3D,
    /// 링크 식별자.
    pub link_id: usize,
}

impl LinkGeometry {
    /// TX와 RX 사이의 유클리드 거리.
    pub fn distance(&self) -> f64 {
        let dx = self.rx.x - self.tx.x;
        let dy = self.rx.y - self.tx.y;
        let dz = self.rx.z - self.tx.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

// ---------------------------------------------------------------------------
// 점유 볼륨
// ---------------------------------------------------------------------------

/// 토모그래피 역전을 통해 얻은 3D 점유 그리드.
#[derive(Debug, Clone)]
pub struct OccupancyVolume {
    /// 행 우선 순서(row-major) `[nz][ny][nx]`의 복셀 밀도 목록.
    pub densities: Vec<f64>,
    /// 그리드 차원 정보.
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// 물리적 경계 범위.
    pub bounds: [f64; 6],
    /// 점유된 복셀 수 (밀도 > 임계값).
    pub occupied_count: usize,
    /// 전체 복셀 수.
    pub total_voxels: usize,
    /// 수렴 시 솔버의 잔차(residual).
    pub residual: f64,
    /// 사용된 반복 횟수.
    pub iterations: usize,
}

impl OccupancyVolume {
    /// 복셀 (ix, iy, iz)의 밀도를 가져옵니다. 범위를 벗어나면 None을 반환합니다.
    pub fn get(&self, ix: usize, iy: usize, iz: usize) -> Option<f64> {
        if ix < self.nx && iy < self.ny && iz < self.nz {
            Some(self.densities[iz * self.ny * self.nx + iy * self.nx + ix])
        } else {
            None
        }
    }

    /// 각 축 방향의 복셀 크기.
    pub fn voxel_size(&self) -> [f64; 3] {
        [
            (self.bounds[3] - self.bounds[0]) / self.nx as f64,
            (self.bounds[4] - self.bounds[1]) / self.ny as f64,
            (self.bounds[5] - self.bounds[2]) / self.nz as f64,
        ]
    }

    /// 복셀 (ix, iy, iz)의 중심 위치를 반환합니다.
    pub fn voxel_center(&self, ix: usize, iy: usize, iz: usize) -> Position3D {
        let vs = self.voxel_size();
        Position3D {
            x: self.bounds[0] + (ix as f64 + 0.5) * vs[0],
            y: self.bounds[1] + (iy as f64 + 0.5) * vs[1],
            z: self.bounds[2] + (iz as f64 + 0.5) * vs[2],
        }
    }
}

// ---------------------------------------------------------------------------
// 토모그래피 솔버
// ---------------------------------------------------------------------------

/// 개략적 RF 토모그래피 솔버.
///
/// TX-RX 링크 집합과 링크별 감쇄 측정값이 주어지면, 
/// L1 정규화된 최소 자승법(least squares)을 사용하여 3D 점유 볼륨을 재구성합니다.
pub struct RfTomographer {
    config: TomographyConfig,
    /// 사전 계산된 가중치 행렬: `weight_matrix[link_idx]`는 
    /// (복셀_인덱스, 가중치) 쌍의 목록입니다.
    weight_matrix: Vec<Vec<(usize, f64)>>,
    /// 전체 복셀 수.
    n_voxels: usize,
}

impl RfTomographer {
    /// 주어진 설정과 링크 기하학 정보를 사용하여 새로운 토모그래퍼를 생성합니다.
    pub fn new(config: TomographyConfig, links: &[LinkGeometry]) -> Result<Self, TomographyError> {
        if links.len() < config.min_links {
            return Err(TomographyError::InsufficientLinks {
                needed: config.min_links,
                got: links.len(),
            });
        }
        if config.nx == 0 || config.ny == 0 || config.nz == 0 {
            return Err(TomographyError::InvalidGrid(
                "그리드 차원은 0보다 커야 합니다".into(),
            ));
        }

        let n_voxels = config
            .nx
            .checked_mul(config.ny)
            .and_then(|v| v.checked_mul(config.nz))
            .ok_or_else(|| {
                TomographyError::InvalidGrid(format!(
                    "그리드 차원 오버플로: {}x{}x{}",
                    config.nx, config.ny, config.nz
                ))
            })?;

        // 가중치 행렬 사전 계산
        let weight_matrix: Vec<Vec<(usize, f64)>> = links
            .iter()
            .map(|link| compute_link_weights(link, &config))
            .collect();

        // 최소한 하나의 링크는 어떤 복셀이라도 가로지르는지 확인
        let total_weights: usize = weight_matrix.iter().map(|w| w.len()).sum();
        if total_weights == 0 {
            return Err(TomographyError::NoIntersections);
        }

        Ok(Self {
            config,
            weight_matrix,
            n_voxels,
        })
    }

    /// 링크별 감쇄 측정값으로부터 점유 상태를 재구성합니다.
    ///
    /// `attenuations`는 링크당 하나의 항목을 가집니다 (`new`에 전달된 링크 순서와 동일). 
    /// 높은 감쇄량은 링크 경로상에 더 많은 장애물이 있음을 나타냅니다.
    pub fn reconstruct(&self, attenuations: &[f64]) -> Result<OccupancyVolume, TomographyError> {
        if attenuations.len() != self.weight_matrix.len() {
            return Err(TomographyError::ObservationMismatch {
                expected: self.weight_matrix.len(),
                got: attenuations.len(),
            });
        }

        // L1 최소화를 위한 ISTA (Iterative Shrinkage-Thresholding Algorithm)
        // 목적 함수: min ||Wx - y||^2 + lambda * ||x||_1
        let mut x = vec![0.0_f64; self.n_voxels];
        let n_links = attenuations.len();

        // 단계 크기 추정: 1 / L (여기서 L은 ||Wx - y||^2 그래디언트의 Lipschitz 상수, 
        // 즉 W^T W의 스펙트럼 노름임). ||W^T W|| <= ||W||_F^2 이므로, 
        // 안전한 상한선으로 W의 프로베니우스 노름 제곱(모든 요소의 제곱합)을 사용함.
        let frobenius_sq: f64 = self
            .weight_matrix
            .iter()
            .flat_map(|ws| ws.iter().map(|&(_, w)| w * w))
            .sum();
        let lipschitz = frobenius_sq.max(1e-10);
        let step_size = 1.0 / lipschitz;

        let mut residual = 0.0_f64;
        let mut iterations = 0;

        for iter in 0..self.config.max_iterations {
            // 그래디언트 계산: W^T (Wx - y)
            let mut gradient = vec![0.0_f64; self.n_voxels];
            residual = 0.0;

            for (link_idx, weights) in self.weight_matrix.iter().enumerate() {
                // 순방향(Forward): 이 링크에 대한 Wx 계산
                let predicted: f64 = weights.iter().map(|&(idx, w)| w * x[idx]).sum();
                let diff = predicted - attenuations[link_idx];
                residual += diff * diff;

                // 역방향(Backward): 그래디언트 누적
                for &(idx, w) in weights {
                    gradient[idx] += w * diff;
                }
            }

            residual = (residual / n_links as f64).sqrt();

            // 그래디언트 단계 + 소프트 임계값 적용 (proximal L1)
            let mut max_change = 0.0_f64;
            for i in 0..self.n_voxels {
                let new_val = x[i] - step_size * gradient[i];
                // 소프트 임계값 (Soft thresholding)
                let threshold = self.config.lambda * step_size;
                let shrunk = if new_val > threshold {
                    new_val - threshold
                } else if new_val < -threshold {
                    new_val + threshold
                } else {
                    0.0
                };
                // 비음수성 제약 조건 (밀도는 0 이상이어야 함)
                let clamped = shrunk.max(0.0);
                max_change = max_change.max((clamped - x[i]).abs());
                x[i] = clamped;
            }

            iterations = iter + 1;

            if max_change < self.config.tolerance {
                break;
            }
        }

        // 점유된 복셀 카운트 (밀도 > 0.01)
        let occupied_count = x.iter().filter(|&&d| d > 0.01).count();

        Ok(OccupancyVolume {
            densities: x,
            nx: self.config.nx,
            ny: self.config.ny,
            nz: self.config.nz,
            bounds: self.config.bounds,
            occupied_count,
            total_voxels: self.n_voxels,
            residual,
            iterations,
        })
    }

    /// 이 토모그래퍼에 설정된 링크 수.
    pub fn n_links(&self) -> usize {
        self.weight_matrix.len()
    }

    /// 그리드의 전체 복셀 수.
    pub fn n_voxels(&self) -> usize {
        self.n_voxels
    }
}

// ---------------------------------------------------------------------------
// 가중치 계산 (단순화된 레이-복셀 교차 검사)
// ---------------------------------------------------------------------------

/// 링크와 복셀 그리드 간의 교차 가중치를 계산합니다.
///
/// DDA (Digital Differential Analyzer) 레이-마칭 알고리즘을 사용합니다:
/// 1. TX에서 RX로 광선을 따라 이동하며, 각 단계에서 가장 가까운 복셀 경계로 전진함.
/// 2. 각 광선 복셀에서 Fresnel 반경만큼 확장하여 주변 복셀들을 검사함.
/// 3. 중복 처리를 피하기 위해 방문 여부(visited) 비트벡터를 사용함.
/// 4. 가중치 = `1.0 - 거리 / Fresnel_반경`.
///
/// 이 방식은 O(nx*ny*nz)가 아닌 O(광선_길이 / 복셀_크기)이므로 
/// 대형 그리드에서 속도가 비약적으로 빠릅니다.
fn compute_link_weights(link: &LinkGeometry, config: &TomographyConfig) -> Vec<(usize, f64)> {
    let vx = (config.bounds[3] - config.bounds[0]) / config.nx as f64;
    let vy = (config.bounds[4] - config.bounds[1]) / config.ny as f64;
    let vz = (config.bounds[5] - config.bounds[2]) / config.nz as f64;

    // Fresnel 존 반폭 (근사치)
    let link_dist = link.distance();
    let wavelength = 0.06; // ~5 GHz
    let fresnel_radius = (wavelength * link_dist / 4.0).sqrt().max(vx.max(vy));

    let dx = link.rx.x - link.tx.x;
    let dy = link.rx.y - link.tx.y;
    let dz = link.rx.z - link.tx.z;

    let n_voxels = config.nx * config.ny * config.nz;
    let mut visited = vec![false; n_voxels];
    let mut weights = Vec::new();

    // 복셀 단위의 Fresnel 확장 반경.
    let expand_x = (fresnel_radius / vx).ceil() as isize;
    let expand_y = (fresnel_radius / vy).ceil() as isize;
    let expand_z = (fresnel_radius / vz).ceil() as isize;

    // DDA 초기화: 복셀 좌표계의 TX 위치에서 시작.
    let start_vx = (link.tx.x - config.bounds[0]) / vx;
    let start_vy = (link.tx.y - config.bounds[1]) / vy;
    let start_vz = (link.tx.z - config.bounds[2]) / vz;

    let end_vx = (link.rx.x - config.bounds[0]) / vx;
    let end_vy = (link.rx.y - config.bounds[1]) / vy;
    let end_vz = (link.rx.z - config.bounds[2]) / vz;

    let ray_dx = end_vx - start_vx;
    let ray_dy = end_vy - start_vy;
    let ray_dz = end_vz - start_vz;

    // DDA 단계 수: 최대 복셀 범위를 가로지름.
    let steps = (ray_dx.abs().max(ray_dy.abs()).max(ray_dz.abs()).ceil() as usize).max(1);
    let inv_steps = 1.0 / steps as f64;

    for step in 0..=steps {
        let t = step as f64 * inv_steps;
        let rx = start_vx + t * ray_dx;
        let ry = start_vy + t * ray_dy;
        let rz = start_vz + t * ray_dz;

        let base_ix = rx.floor() as isize;
        let base_iy = ry.floor() as isize;
        let base_iz = rz.floor() as isize;

        // Fresnel 반경만큼 주변 복셀들을 확인하기 위해 확장.
        for diz in -expand_z..=expand_z {
            let iz = base_iz + diz;
            if iz < 0 || iz >= config.nz as isize { continue; }
            for diy in -expand_y..=expand_y {
                let iy = base_iy + diy;
                if iy < 0 || iy >= config.ny as isize { continue; }
                for dix in -expand_x..=expand_x {
                    let ix = base_ix + dix;
                    if ix < 0 || ix >= config.nx as isize { continue; }

                    let idx = iz as usize * config.ny * config.nx
                        + iy as usize * config.nx
                        + ix as usize;

                    if visited[idx] { continue; }

                    let cx = config.bounds[0] + (ix as f64 + 0.5) * vx;
                    let cy = config.bounds[1] + (iy as f64 + 0.5) * vy;
                    let cz = config.bounds[2] + (iz as f64 + 0.5) * vz;

                    let dist = point_to_segment_distance(
                        cx, cy, cz,
                        link.tx.x, link.tx.y, link.tx.z,
                        dx, dy, dz, link_dist,
                    );

                    if dist < fresnel_radius {
                        let w = 1.0 - dist / fresnel_radius;
                        weights.push((idx, w));
                    }
                    visited[idx] = true;
                }
            }
        }
    }

    weights
}

/// 점 (px,py,pz)에서 시작점(sx,sy,sz)과 방향(dx,dy,dz) 및 
/// 길이(seg_len)로 정의된 선분까지의 거리를 계산합니다.
fn point_to_segment_distance(
    px: f64,
    py: f64,
    pz: f64,
    sx: f64,
    sy: f64,
    sz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    seg_len: f64,
) -> f64 {
    if seg_len < 1e-12 {
        return ((px - sx).powi(2) + (py - sy).powi(2) + (pz - sz).powi(2)).sqrt();
    }

    // 선분 위로 점 투영: t = dot(P-S, D) / |D|^2
    let t = ((px - sx) * dx + (py - sy) * dy + (pz - sz) * dz) / (seg_len * seg_len);
    let t_clamped = t.clamp(0.0, 1.0);

    let closest_x = sx + t_clamped * dx;
    let closest_y = sy + t_clamped * dy;
    let closest_z = sz + t_clamped * dz;

    ((px - closest_x).powi(2) + (py - closest_y).powi(2) + (pz - closest_z).powi(2)).sqrt()
}

// ---------------------------------------------------------------------------
// 테스트 코드
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_tomographer_creation() {
        let links = make_square_links();
        let config = TomographyConfig {
            min_links: 8,
            ..Default::default()
        };
        let tomo = RfTomographer::new(config, &links).unwrap();
        assert_eq!(tomo.n_links(), 12);
        assert_eq!(tomo.n_voxels(), 8 * 8 * 4);
    }
...
    #[test]
    fn test_zero_attenuation_empty_room() {
        let links = make_square_links();
        let config = TomographyConfig {
            min_links: 8,
            ..Default::default()
        };
        let tomo = RfTomographer::new(config, &links).unwrap();

        // 감쇄량 0 = 빈 방
        let attenuations = vec![0.0; tomo.n_links()];
        let volume = tomo.reconstruct(&attenuations).unwrap();

        assert_eq!(volume.total_voxels, 8 * 8 * 4);
        // 모든 밀도는 0이거나 0에 가까워야 함
        assert!(
            volume.occupied_count == 0,
            "빈 방은 점유된 복셀이 없어야 함, 실제값: {}",
            volume.occupied_count
        );
    }

    #[test]
    fn test_nonzero_attenuation_produces_density() {
...
        let tomo = RfTomographer::new(config, &links).unwrap();

        // 차단된 링크를 나타내는 강한 감쇄 발생
        let attenuations: Vec<f64> = (0..tomo.n_links()).map(|i| 5.0 + 1.0 * i as f64).collect();
        let volume = tomo.reconstruct(&attenuations).unwrap();

        // 일부 복셀의 밀도가 무시할 수 없는 수준인지 확인
        let any_nonzero = volume.densities.iter().any(|&d| d > 1e-6);
        assert!(
            any_nonzero,
            "0이 아닌 감쇄량은 0이 아닌 복셀 밀도를 생성해야 함"
        );
    }
...
    #[test]
    fn test_voxel_access() {
...
        let volume = tomo.reconstruct(&attenuations).unwrap();

        // 유효한 접근
        assert!(volume.get(0, 0, 0).is_some());
        assert!(volume.get(7, 7, 3).is_some());
        // 범위를 벗어난 접근
        assert!(volume.get(8, 0, 0).is_none());
        assert!(volume.get(0, 8, 0).is_none());
        assert!(volume.get(0, 0, 4).is_none());
    }
...
    #[test]
    fn test_point_to_segment_distance() {
        // 선분 위에 직접 있는 점
        let d = point_to_segment_distance(0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
        assert!(d < 1e-10);

        // 중심점 위로 1유닛 떨어져 있는 점
        let d = point_to_segment_distance(0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
        assert!((d - 1.0).abs() < 1e-10);
    }
...
}
