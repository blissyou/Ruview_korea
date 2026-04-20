//! WiFi-DensePose 신호 처리 라이브러리
//!
//! 이 크레이트(crate)는 WiFi 기반 사람 포즈 추정을 위한 신호 처리 기능을 제공합니다.
//! CSI(Channel State Information) 처리, 위상 보정(sanitization), 특징 추출, 
//! 그리고 움직임 감지 로직을 포함합니다.
//!
//! # 주요 기능
//!
//! - **CSI 처리**: 전처리, 노이즈 제거, 윈도잉(windowing) 및 정규화
//! - **위상 보정**: 위상 언래핑(unwrapping), 이상치 제거 및 스무딩
//! - **특징 추출**: 진폭, 위상, 상관관계, 도플러(Doppler) 및 PSD(전력 스펙트럼 밀도) 특징
//! - **움직임 감지**: 신뢰도 점수를 포함한 사람 존재 감지
//!
//! # 예제
//!
//! ```rust,no_run
//! use wifi_densepose_signal::{
//!     CsiProcessor, CsiProcessorConfig,
//!     PhaseSanitizer, PhaseSanitizerConfig,
//!     MotionDetector,
//! };
//!
//! // CSI 프로세서 설정
//! let config = CsiProcessorConfig::builder()
//!     .sampling_rate(1000.0)
//!     .window_size(256)
//!     .overlap(0.5)
//!     .noise_threshold(-30.0)
//!     .build();
//!
//! let processor = CsiProcessor::new(config);
//! ```

pub mod bvp;
pub mod csi_processor;
pub mod csi_ratio;
pub mod features;
pub mod fresnel;
pub mod hampel;
pub mod hardware_norm;
pub mod motion;
pub mod phase_sanitizer;
pub mod ruvsense;
pub mod spectrogram;
pub mod subcarrier_selection;

// 편의를 위해 주요 타입들을 다시 내보내기(Re-export) 함
pub use csi_processor::{
    CsiData, CsiDataBuilder, CsiPreprocessor, CsiProcessor, CsiProcessorConfig,
    CsiProcessorConfigBuilder, CsiProcessorError,
};
pub use features::{
    AmplitudeFeatures, CsiFeatures, CorrelationFeatures, DopplerFeatures, FeatureExtractor,
    FeatureExtractorConfig, PhaseFeatures, PowerSpectralDensity,
};
pub use motion::{
    HumanDetectionResult, MotionAnalysis, MotionDetector, MotionDetectorConfig, MotionScore,
};
pub use hardware_norm::{
    AmplitudeStats, CanonicalCsiFrame, HardwareNormError, HardwareNormalizer, HardwareType,
};
pub use phase_sanitizer::{
    PhaseSanitizationError, PhaseSanitizer, PhaseSanitizerConfig, UnwrappingMethod,
};

/// 라이브러리 버전
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// 신호 처리 연산을 위한 공통 결과(Result) 타입
pub type Result<T> = std::result::Result<T, SignalError>;

/// 신호 처리 연산을 위한 통합 에러 타입
#[derive(Debug, thiserror::Error)]
pub enum SignalError {
    /// CSI 처리 에러
    #[error("CSI 처리 에러: {0}")]
    CsiProcessing(#[from] CsiProcessorError),

    /// 위상 보정 에러
    #[error("위상 보정 에러: {0}")]
    PhaseSanitization(#[from] PhaseSanitizationError),

    /// 특징 추출 에러
    #[error("특징 추출 에러: {0}")]
    FeatureExtraction(String),

    /// 움직임 감지 에러
    #[error("움직임 감지 에러: {0}")]
    MotionDetection(String),

    /// 유효하지 않은 설정
    #[error("유효하지 않은 설정: {0}")]
    InvalidConfig(String),

    /// 데이터 검증 에러
    #[error("데이터 검증 에러: {0}")]
    DataValidation(String),
}

/// 편리한 임포트를 위한 Prelude 모듈
pub mod prelude {
    pub use crate::csi_processor::{CsiData, CsiProcessor, CsiProcessorConfig};
    pub use crate::features::{CsiFeatures, FeatureExtractor};
    pub use crate::motion::{HumanDetectionResult, MotionDetector};
    pub use crate::phase_sanitizer::{PhaseSanitizer, PhaseSanitizerConfig};
    pub use crate::{Result, SignalError};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }
}
