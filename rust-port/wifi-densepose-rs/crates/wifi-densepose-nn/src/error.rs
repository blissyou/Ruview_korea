//! 신경망(NN) 크레이트를 위한 에러 타입 정의 모듈.

use thiserror::Error;

/// 신경망 연산을 위한 Result 타입 별칭
pub type NnResult<T> = Result<T, NnError>;

/// 신경망 관련 에러 열거형
#[derive(Error, Debug)]
pub enum NnError {
    /// 설정 유효성 검사 에러
    #[error("설정 오류: {0}")]
    Config(String),

    /// 모델 로딩 에러
    #[error("모델 로드 실패: {0}")]
    ModelLoad(String),

    /// 추론 실행 에러
    #[error("추론 실패: {0}")]
    Inference(String),

    /// 형태(Shape) 불일치 에러
    #[error("형태 불일치: 예상치 {expected:?}, 실제값 {actual:?}")]
    ShapeMismatch {
        /// 예상된 형태
        expected: Vec<usize>,
        /// 실제 입력된 형태
        actual: Vec<usize>,
    },

    /// 유효하지 않은 입력 데이터 에러
    #[error("유효하지 않은 입력: {0}")]
    InvalidInput(String),

    /// 백엔드 사용 불가 에러
    #[error("백엔드를 사용할 수 없음: {0}")]
    BackendUnavailable(String),

    /// ONNX Runtime 라이브러리 에러
    #[cfg(feature = "onnx")]
    #[error("ONNX Runtime 오류: {0}")]
    OnnxRuntime(#[from] ort::Error),

    /// 입출력(IO) 에러
    #[error("IO 오류: {0}")]
    Io(#[from] std::io::Error),

    /// 직렬화/역직렬화 에러
    #[error("직렬화 오류: {0}")]
    Serialization(#[from] serde_json::Error),

    /// 텐서 연산 에러
    #[error("텐서 연산 오류: {0}")]
    TensorOp(String),

    /// 지원되지 않는 연산 에러
    #[error("지원되지 않는 연산: {0}")]
    Unsupported(String),
}

impl NnError {
    /// 설정 에러 생성
    pub fn config<S: Into<String>>(msg: S) -> Self {
        NnError::Config(msg.into())
    }

    /// 모델 로드 에러 생성
    pub fn model_load<S: Into<String>>(msg: S) -> Self {
        NnError::ModelLoad(msg.into())
    }

    /// 추론 에러 생성
    pub fn inference<S: Into<String>>(msg: S) -> Self {
        NnError::Inference(msg.into())
    }

    /// 형태 불일치 에러 생성
    pub fn shape_mismatch(expected: Vec<usize>, actual: Vec<usize>) -> Self {
        NnError::ShapeMismatch { expected, actual }
    }

    /// 유효하지 않은 입력 에러 생성
    pub fn invalid_input<S: Into<String>>(msg: S) -> Self {
        NnError::InvalidInput(msg.into())
    }

    /// 텐서 연산 에러 생성
    pub fn tensor_op<S: Into<String>>(msg: S) -> Self {
        NnError::TensorOp(msg.into())
    }
}
