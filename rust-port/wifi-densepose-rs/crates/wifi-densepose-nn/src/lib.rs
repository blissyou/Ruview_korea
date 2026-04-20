//! # WiFi-DensePose 신경망(NN) 크레이트
//!
//! 이 크레이트(crate)는 WiFi-DensePose 포즈 추정 시스템을 위한 
//! 신경망 추론 기능을 제공합니다. 유연한 배포를 위해 ONNX Runtime, 
//! tch-rs (PyTorch), 그리고 Candle을 포함한 여러 백엔드를 지원합니다.
//!
//! ## 주요 기능
//!
//! - **DensePose 헤드**: 신체 부위 세분화(Segmentation) 및 UV 좌표 회귀(Regression)
//! - **모달리티 변환기 (Modality Translator)**: CSI 데이터를 시각적 특징 공간으로 변환
//! - **멀티 백엔드 지원**: ONNX, PyTorch (tch), Candle 백엔드 지원
//! - **추론 최적화**: 배치 처리(Batching), GPU 가속 및 모델 캐싱
//!
//! ## 예제
//!
//! ```rust,ignore
//! use wifi_densepose_nn::{InferenceEngine, DensePoseConfig, OnnxBackend};
//!
//! // ONNX 백엔드를 사용하는 추론 엔진 생성
//! let config = DensePoseConfig::default();
//! let backend = OnnxBackend::from_file("model.onnx")?;
//! let engine = InferenceEngine::new(backend, config)?;
//!
//! // 추론 실행
//! let input = ndarray::Array4::zeros((1, 256, 64, 64));
//! let output = engine.infer(&input)?;
//! ```

#![warn(missing_docs)]
#![warn(rustdoc::missing_doc_code_examples)]
#![deny(unsafe_code)]

pub mod densepose;
pub mod error;
pub mod inference;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod tensor;
pub mod translator;

// 편의를 위해 주요 타입들을 다시 내보내기(Re-export) 함
pub use densepose::{DensePoseConfig, DensePoseHead, DensePoseOutput};
pub use error::{NnError, NnResult};
pub use inference::{Backend, InferenceEngine, InferenceOptions};
#[cfg(feature = "onnx")]
pub use onnx::{OnnxBackend, OnnxSession};
pub use tensor::{Tensor, TensorShape};
pub use translator::{ModalityTranslator, TranslatorConfig, TranslatorOutput};

/// 편리한 임포트를 위한 Prelude 모듈
pub mod prelude {
    pub use crate::densepose::{DensePoseConfig, DensePoseHead, DensePoseOutput};
    pub use crate::error::{NnError, NnResult};
    pub use crate::inference::{Backend, InferenceEngine, InferenceOptions};
    #[cfg(feature = "onnx")]
    pub use crate::onnx::{OnnxBackend, OnnxSession};
    pub use crate::tensor::{Tensor, TensorShape};
    pub use crate::translator::{ModalityTranslator, TranslatorConfig, TranslatorOutput};
}

/// 버전 정보
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// DensePose 모델의 신체 부위 수 (표준 설정 기준)
pub const NUM_BODY_PARTS: usize = 24;

/// UV 좌표 수 (U 및 V)
pub const NUM_UV_COORDINATES: usize = 2;

/// 네트워크의 기본 은닉 채널(Hidden channel) 크기 목록
pub const DEFAULT_HIDDEN_CHANNELS: &[usize] = &[256, 128, 64];
