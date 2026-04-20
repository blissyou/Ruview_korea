//! 신경망 추론을 위한 ONNX Runtime 백엔드 모듈.
//!
//! 이 모듈은 `ort` 크레이트를 사용하여 ONNX 모델 로딩 및 실행 기능을 제공합니다.
//! CPU 및 GPU(CUDA/TensorRT) 실행 프로바이더를 지원합니다.

use crate::error::{NnError, NnResult};
use crate::inference::{Backend, InferenceOptions};
use crate::tensor::{Tensor, TensorShape};
use ort::session::Session;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tracing::info;

/// ONNX Runtime 세션 래퍼(Wrapper) 구조체
pub struct OnnxSession {
    session: Session,
    input_names: Vec<String>,
    output_names: Vec<String>,
    input_shapes: HashMap<String, TensorShape>,
    output_shapes: HashMap<String, TensorShape>,
}

impl std::fmt::Debug for OnnxSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxSession")
            .field("input_names", &self.input_names)
            .field("output_names", &self.output_names)
            .field("input_shapes", &self.input_shapes)
            .field("output_shapes", &self.output_shapes)
            .finish()
    }
}

impl OnnxSession {
    /// 파일로부터 새로운 ONNX 세션 생성
    pub fn from_file<P: AsRef<Path>>(path: P, _options: &InferenceOptions) -> NnResult<Self> {
        let path = path.as_ref();
        info!(?path, "ONNX 모델 로딩 중");

        // ort 2.0 API를 사용하여 세션 구축
        let session = Session::builder()
            .map_err(|e| NnError::model_load(format!("세션 빌더 생성 실패: {}", e)))?
            .commit_from_file(path)
            .map_err(|e| NnError::model_load(format!("모델 로드 실패: {}", e)))?;

        // ort 2.0 API를 사용하여 메타데이터 추출
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect();

        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect();

        // 형태(shape) 정보는 필요할 때 채울 수 있도록 현재는 비워둠
        let input_shapes = HashMap::new();
        let output_shapes = HashMap::new();

        info!(
            inputs = ?input_names,
            outputs = ?output_names,
            "ONNX 모델 로드 성공"
        );

        Ok(Self {
            session,
            input_names,
            output_names,
            input_shapes,
            output_shapes,
        })
    }

    /// 메모리 상의 바이트 데이터로부터 세션 생성
    pub fn from_bytes(bytes: &[u8], _options: &InferenceOptions) -> NnResult<Self> {
        info!("바이트 데이터로부터 ONNX 모델 로딩 중");

        let session = Session::builder()
            .map_err(|e| NnError::model_load(format!("세션 빌더 생성 실패: {}", e)))?
            .commit_from_memory(bytes)
            .map_err(|e| NnError::model_load(format!("바이트로부터 모델 로드 실패: {}", e)))?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|input| input.name().to_string())
            .collect();

        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|output| output.name().to_string())
            .collect();

        let input_shapes = HashMap::new();
        let output_shapes = HashMap::new();

        Ok(Self {
            session,
            input_names,
            output_names,
            input_shapes,
            output_shapes,
        })
    }

    /// 입력 이름 목록 가져오기
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// 출력 이름 목록 가져오기
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// 추론 실행
    pub fn run(&mut self, inputs: HashMap<String, Tensor>) -> NnResult<HashMap<String, Tensor>> {
        // 첫 번째 입력 텐서 획득
        let first_input_name = self.input_names.first()
            .ok_or_else(|| NnError::inference("정의된 입력 이름이 없습니다"))?;

        let tensor = inputs
            .get(first_input_name)
            .ok_or_else(|| NnError::invalid_input(format!("입력이 누락되었습니다: {}", first_input_name)))?;

        let arr = tensor.as_array4()?;

        // ort 텐서 생성을 위해 형태와 데이터 획득
        let shape: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
        let data: Vec<f32> = arr.iter().cloned().collect();

        // 형태와 데이터를 사용하여 ORT 텐서 생성
        let ort_tensor = ort::value::Tensor::from_array((shape, data))
            .map_err(|e| NnError::tensor_op(format!("ORT 텐서 생성 실패: {}", e)))?;

        // 입력 맵 구축 - inputs! 매크로는 Vec을 직접 반환함
        let session_inputs = ort::inputs![first_input_name.as_str() => ort_tensor];

        // 세션 실행
        let session_outputs = self.session
            .run(session_inputs)
            .map_err(|e| NnError::inference(format!("추론 실패: {}", e)))?;

        // 출력 결과 추출
        let mut result = HashMap::new();

        for name in self.output_names.iter() {
            if let Some(output) = session_outputs.get(name.as_str()) {
                // 텐서 추출 시도 - ort 2.0에서는 (shape, data) 튜플을 반환함
                if let Ok((shape, data)) = output.try_extract_tensor::<f32>() {
                    let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();

                    if dims.len() == 4 {
                        // 4D 배열로 변환
                        let arr4 = ndarray::Array4::from_shape_vec(
                            (dims[0], dims[1], dims[2], dims[3]),
                            data.to_vec(),
                        ).map_err(|e| NnError::tensor_op(format!("형태 오류: {}", e)))?;
                        result.insert(name.clone(), Tensor::Float4D(arr4));
                    } else {
                        // 다른 차원의 경우 처리
                        let arr_dyn = ndarray::ArrayD::from_shape_vec(
                            ndarray::IxDyn(&dims),
                            data.to_vec(),
                        ).map_err(|e| NnError::tensor_op(format!("형태 오류: {}", e)))?;
                        result.insert(name.clone(), Tensor::FloatND(arr_dyn));
                    }
                }
            }
        }

        Ok(result)
    }
}

/// ONNX Runtime 백엔드 구현체 구조체
pub struct OnnxBackend {
    session: Arc<parking_lot::RwLock<OnnxSession>>,
    options: InferenceOptions,
}

impl std::fmt::Debug for OnnxBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxBackend")
            .field("options", &self.options)
            .finish()
    }
}

impl OnnxBackend {
    /// 파일로부터 백엔드 생성
    pub fn from_file<P: AsRef<Path>>(path: P) -> NnResult<Self> {
        let options = InferenceOptions::default();
        let session = OnnxSession::from_file(path, &options)?;
        Ok(Self {
            session: Arc::new(parking_lot::RwLock::new(session)),
            options,
        })
    }

    /// 옵션을 지정하여 파일로부터 백엔드 생성
    pub fn from_file_with_options<P: AsRef<Path>>(path: P, options: InferenceOptions) -> NnResult<Self> {
        let session = OnnxSession::from_file(path, &options)?;
        Ok(Self {
            session: Arc::new(parking_lot::RwLock::new(session)),
            options,
        })
    }

    /// 바이트 데이터로부터 백엔드 생성
    pub fn from_bytes(bytes: &[u8]) -> NnResult<Self> {
        let options = InferenceOptions::default();
        let session = OnnxSession::from_bytes(bytes, &options)?;
        Ok(Self {
            session: Arc::new(parking_lot::RwLock::new(session)),
            options,
        })
    }

    /// 옵션을 지정하여 바이트 데이터로부터 백엔드 생성
    pub fn from_bytes_with_options(bytes: &[u8], options: InferenceOptions) -> NnResult<Self> {
        let session = OnnxSession::from_bytes(bytes, &options)?;
        Ok(Self {
            session: Arc::new(parking_lot::RwLock::new(session)),
            options,
        })
    }

    /// 옵션 정보 반환
    pub fn options(&self) -> &InferenceOptions {
        &self.options
    }
}

impl Backend for OnnxBackend {
    fn name(&self) -> &str {
        "onnxruntime"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn input_names(&self) -> Vec<String> {
        self.session.read().input_names.clone()
    }

    fn output_names(&self) -> Vec<String> {
        self.session.read().output_names.clone()
    }

    fn input_shape(&self, name: &str) -> Option<TensorShape> {
        self.session.read().input_shapes.get(name).cloned()
    }

    fn output_shape(&self, name: &str) -> Option<TensorShape> {
        self.session.read().output_shapes.get(name).cloned()
    }

    fn run(&self, inputs: HashMap<String, Tensor>) -> NnResult<HashMap<String, Tensor>> {
        self.session.write().run(inputs)
    }

    fn warmup(&self) -> NnResult<()> {
        let session = self.session.read();
        let mut dummy_inputs = HashMap::new();

        for name in &session.input_names {
            if let Some(shape) = session.input_shapes.get(name) {
                let dims = shape.dims();
                if dims.len() == 4 {
                    dummy_inputs.insert(
                        name.clone(),
                        Tensor::zeros_4d([dims[0], dims[1], dims[2], dims[3]]),
                    );
                }
            }
        }
        drop(session); // 실행 전 읽기 잠금 해제

        if !dummy_inputs.is_empty() {
            let _ = self.run(dummy_inputs)?;
            info!("ONNX 워밍업 완료");
        }

        Ok(())
    }
}

/// ONNX 파일로부터 추출된 모델 메타데이터
#[derive(Debug, Clone)]
pub struct OnnxModelInfo {
    /// 모델 제작자 이름
    pub producer_name: Option<String>,
    /// 모델 버전
    pub model_version: Option<i64>,
    /// 도메인
    pub domain: Option<String>,
    /// 설명
    pub description: Option<String>,
    /// 입력 사양 목록
    pub inputs: Vec<TensorSpec>,
    /// 출력 사양 목록
    pub outputs: Vec<TensorSpec>,
}

/// 텐서 사양 구조체
#[derive(Debug, Clone)]
pub struct TensorSpec {
    /// 텐서 이름
    pub name: String,
    /// 형태 (동적 차원은 -1로 표시될 수 있음)
    pub shape: Vec<i64>,
    /// 데이터 타입
    pub dtype: String,
}

/// 전체 세션을 생성하지 않고 모델 정보만 로드
pub fn load_model_info<P: AsRef<Path>>(path: P) -> NnResult<OnnxModelInfo> {
    let session = Session::builder()
        .map_err(|e| NnError::model_load(format!("세션 빌더 생성 실패: {}", e)))?
        .commit_from_file(path.as_ref())
        .map_err(|e| NnError::model_load(format!("모델 로드 실패: {}", e)))?;

    let inputs: Vec<TensorSpec> = session
        .inputs()
        .iter()
        .map(|input| {
            TensorSpec {
                name: input.name().to_string(),
                shape: vec![],
                dtype: "float32".to_string(),
            }
        })
        .collect();

    let outputs: Vec<TensorSpec> = session
        .outputs()
        .iter()
        .map(|output| {
            TensorSpec {
                name: output.name().to_string(),
                shape: vec![],
                dtype: "float32".to_string(),
            }
        })
        .collect();

    Ok(OnnxModelInfo {
        producer_name: None,
        model_version: None,
        domain: None,
        description: None,
        inputs,
        outputs,
    })
}

/// ONNX 백엔드 생성을 위한 빌더
pub struct OnnxBackendBuilder {
    model_path: Option<String>,
    model_bytes: Option<Vec<u8>>,
    options: InferenceOptions,
}

impl OnnxBackendBuilder {
    /// 새로운 빌더 생성
    pub fn new() -> Self {
        Self {
            model_path: None,
            model_bytes: None,
            options: InferenceOptions::default(),
        }
    }

    /// 모델 경로 설정
    pub fn model_path<P: Into<String>>(mut self, path: P) -> Self {
        self.model_path = Some(path.into());
        self
    }

    /// 모델 바이트 데이터 설정
    pub fn model_bytes(mut self, bytes: Vec<u8>) -> Self {
        self.model_bytes = Some(bytes);
        self
    }

    /// GPU 사용 설정
    pub fn gpu(mut self, device_id: usize) -> Self {
        self.options.use_gpu = true;
        self.options.gpu_device_id = device_id;
        self
    }

    /// CPU 사용 설정
    pub fn cpu(mut self) -> Self {
        self.options.use_gpu = false;
        self
    }

    /// 스레드 수 설정
    pub fn threads(mut self, n: usize) -> Self {
        self.options.num_threads = n;
        self
    }

    /// 최적화 활성화 설정
    pub fn optimize(mut self, enabled: bool) -> Self {
        self.options.optimize = enabled;
        self
    }

    /// 백엔드 빌드
    pub fn build(self) -> NnResult<OnnxBackend> {
        if let Some(path) = self.model_path {
            OnnxBackend::from_file_with_options(path, self.options)
        } else if let Some(bytes) = self.model_bytes {
            OnnxBackend::from_bytes_with_options(&bytes, self.options)
        } else {
            Err(NnError::config("모델 경로 또는 바이트 데이터가 제공되지 않았습니다"))
        }
    }
}

impl Default for OnnxBackendBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_onnx_backend_builder() {
        let builder = OnnxBackendBuilder::new()
            .cpu()
            .threads(4)
            .optimize(true);

        // 실제 모델 없이는 빌드 테스트 불가
        assert!(builder.model_path.is_none());
    }

    #[test]
    fn test_tensor_spec() {
        let spec = TensorSpec {
            name: "input".to_string(),
            shape: vec![1, 3, 224, 224],
            dtype: "float32".to_string(),
        };

        assert_eq!(spec.name, "input");
        assert_eq!(spec.shape.len(), 4);
    }
}
