//! # WiFi-DensePose 핵심(Core) 모듈
//!
//! WiFi-DensePose 포즈 추정 시스템을 위한 핵심 타입, 트레이트(Traits), 및 유틸리티.
//!
//! 이 크레이트(crate)는 WiFi-DensePose 생태계 전반에서 사용되는 기초 구성 요소를 제공합니다:
//!
//! - **핵심 데이터 타입**: WiFi CSI 데이터 및 포즈 추정 결과를 나타내는 [`CsiFrame`], 
//!   [`ProcessedSignal`], [`PoseEstimate`], [`PersonPose`], 그리고 [`Keypoint`].
//!
//! - **에러 타입**: [`error`] 모듈을 통한 포괄적인 에러 처리. 각 하위 시스템별로 구체적인 에러 타입 제공.
//!
//! - **트레이트(Traits)**: 신호 처리, 신경망 추론, 데이터 영구 저장을 위한 규약을 정의하는 
//!   [`SignalProcessor`], [`NeuralInference`], [`DataStore`] 등의 핵심 추상화 계층.
//!
//! - **유틸리티**: 코드베이스 전반에서 공통으로 사용되는 헬퍼 함수 및 타입.
//!
//! ## 기능 플래그(Feature Flags)
//!
//! - `std` (기본값): 표준 라이브러리 지원 활성화
//! - `serde`: serde를 통한 직렬화/역직렬화 지원 활성화
//! - `async`: 비동기 트레이트 정의 활성화
//!
//! ## 예제
//!
//! ```rust
//! use wifi_densepose_core::{CsiFrame, Keypoint, KeypointType, Confidence};
//!
//! // 높은 신뢰도를 가진 키포인트 생성
//! let keypoint = Keypoint::new(
//!     KeypointType::Nose,
//!     0.5,
//!     0.3,
//!     Confidence::new(0.95).unwrap(),
//! );
//!
//! assert!(keypoint.is_visible());
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(not(feature = "std"))]
extern crate alloc;

pub mod error;
pub mod traits;
pub mod types;
pub mod utils;

// 크레이트 루트에서 자주 사용되는 타입들을 다시 내보내기(Re-export) 함
pub use error::{CoreError, CoreResult, SignalError, InferenceError, StorageError};
pub use traits::{SignalProcessor, NeuralInference, DataStore};
pub use types::{
    // CSI 타입
    CsiFrame, CsiMetadata, AntennaConfig,
    // 신호(Signal) 타입
    ProcessedSignal, SignalFeatures, FrequencyBand,
    // 포즈(Pose) 타입
    PoseEstimate, PersonPose, Keypoint, KeypointType,
    // 공통 타입
    Confidence, Timestamp, FrameId, DeviceId,
    // 바운딩 박스
    BoundingBox,
};

/// 크레이트 버전
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// 인당 최대 키포인트 수 (COCO 형식 기준)
pub const MAX_KEYPOINTS: usize = 17;

/// WiFi CSI에서 일반적으로 사용되는 최대 서브캐리어 수
pub const MAX_SUBCARRIERS: usize = 256;

/// 키포인트 가시성 판단을 위한 기본 신뢰도 임계값
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.5;

/// 편리한 임포트를 위한 Prelude 모듈.
///
/// 자주 사용되는 타입과 트레이트들을 모아둔 모듈입니다.
///
/// ```rust
/// use wifi_densepose_core::prelude::*;
/// ```
pub mod prelude {

    pub use crate::error::{CoreError, CoreResult};
    pub use crate::traits::{DataStore, NeuralInference, SignalProcessor};
    pub use crate::types::{
        AntennaConfig, BoundingBox, Confidence, CsiFrame, CsiMetadata, DeviceId, FrameId,
        FrequencyBand, Keypoint, KeypointType, PersonPose, PoseEstimate, ProcessedSignal,
        SignalFeatures, Timestamp,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_is_valid() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_constants() {
        assert_eq!(MAX_KEYPOINTS, 17);
        assert!(MAX_SUBCARRIERS > 0);
        assert!(DEFAULT_CONFIDENCE_THRESHOLD > 0.0);
        assert!(DEFAULT_CONFIDENCE_THRESHOLD < 1.0);
    }
}
