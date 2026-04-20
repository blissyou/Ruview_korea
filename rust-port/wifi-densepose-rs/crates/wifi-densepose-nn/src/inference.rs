//! 신경망 백엔드를 위한 추론 엔진 추상화 모듈.
//!
//! 이 모듈은 다양한 백엔드(ONNX Runtime, tch-rs, Candle)에 걸쳐 
//! 추론을 실행하기 위한 통합된 인터페이스를 제공합니다.

use crate::densepose::{DensePoseConfig, DensePoseOutput};
use crate::error::{NnError, NnResult};
use crate::tensor::{Tensor, TensorShape};
use crate::translator::TranslatorConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, info, instrument};

/// 추론 실행을 위한 옵션 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceOptions {
    /// 추론 배치(batch) 크기
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// GPU 가속 사용 여부
    #[serde(default)]
    pub use_gpu: bool,
    /// GPU 기기 ID (GPU 사용 시)
    #[serde(default)]
    pub gpu_device_id: usize,
    /// 추론을 위한 CPU 스레드 수
    #[serde(default = "default_num_threads")]
    pub num_threads: usize,
    /// 모델 최적화 및 연산 퓨전(fusion) 활성화 여부
    #[serde(default = "default_optimize")]
    pub optimize: bool,
    /// 바이트 단위의 메모리 제한 (0 = 무제한)
    #[serde(default)]
    pub memory_limit: usize,
    /// 프로파일링 활성화 여부
    #[serde(default)]
    pub profiling: bool,
}

fn default_batch_size() -> usize {
    1
}

fn default_num_threads() -> usize {
    4
}

fn default_optimize() -> bool {
    true
}

impl Default for InferenceOptions {
    fn default() -> Self {
        Self {
            batch_size: default_batch_size(),
            use_gpu: false,
            gpu_device_id: 0,
            num_threads: default_num_threads(),
            optimize: default_optimize(),
            memory_limit: 0,
            profiling: false,
        }
    }
}

impl InferenceOptions {
    /// CPU 추론을 위한 옵션 생성
    pub fn cpu() -> Self {
        Self::default()
    }

    /// GPU 추론을 위한 옵션 생성
    pub fn gpu(device_id: usize) -> Self {
        Self {
            use_gpu: true,
            gpu_device_id: device_id,
            ..Default::default()
        }
    }

    /// 배치 크기 설정
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// 스레드 수 설정
    pub fn with_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads;
        self
    }
}

/// 서로 다른 추론 엔진들을 위한 백엔드 트레이트(Trait)
pub trait Backend: Send + Sync {
    /// 백엔드 이름 가져오기
    fn name(&self) -> &str;

    /// 백엔드 사용 가능 여부 확인
    fn is_available(&self) -> bool;

    /// 입력 이름 목록 가져오기
    fn input_names(&self) -> Vec<String>;

    /// 출력 이름 목록 가져오기
    fn output_names(&self) -> Vec<String>;

    /// 특정 입력 이름에 대한 텐서 형태(shape) 가져오기
    fn input_shape(&self, name: &str) -> Option<TensorShape>;

    /// 특정 출력 이름에 대한 텐서 형태 가져오기
    fn output_shape(&self, name: &str) -> Option<TensorShape>;

    /// 추론 실행
    fn run(&self, inputs: HashMap<String, Tensor>) -> NnResult<HashMap<String, Tensor>>;

    /// 단일 입력에 대해 추론 실행
    fn run_single(&self, input: &Tensor) -> NnResult<Tensor> {
        let input_names = self.input_names();
        let output_names = self.output_names();

        if input_names.is_empty() {
            return Err(NnError::inference("정의된 입력 이름이 없습니다"));
        }
        if output_names.is_empty() {
            return Err(NnError::inference("정의된 출력 이름이 없습니다"));
        }

        let mut inputs = HashMap::new();
        inputs.insert(input_names[0].clone(), input.clone());

        let outputs = self.run(inputs)?;
        outputs
            .into_iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| NnError::inference("반환된 출력이 없습니다"))
    }

    /// 모델 워밍업 (최적화를 위한 선택적 사전 실행)
    fn warmup(&self) -> NnResult<()> {
        Ok(())
    }

    /// 바이트 단위의 메모리 사용량 가져오기
    fn memory_usage(&self) -> usize {
        0
    }
}

/// 테스트를 위한 목(Mock) 백엔드
#[derive(Debug)]
pub struct MockBackend {
    name: String,
    input_shapes: HashMap<String, TensorShape>,
    output_shapes: HashMap<String, TensorShape>,
}

impl MockBackend {
    /// 새로운 목 백엔드 생성
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            input_shapes: HashMap::new(),
            output_shapes: HashMap::new(),
        }
    }

    /// 입력 정의 추가
    pub fn with_input(mut self, name: impl Into<String>, shape: TensorShape) -> Self {
        self.input_shapes.insert(name.into(), shape);
        self
    }

    /// 출력 정의 추가
    pub fn with_output(mut self, name: impl Into<String>, shape: TensorShape) -> Self {
        self.output_shapes.insert(name.into(), shape);
        self
    }
}

impl Backend for MockBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_available(&self) -> bool {
        true
    }

    fn input_names(&self) -> Vec<String> {
        self.input_shapes.keys().cloned().collect()
    }

    fn output_names(&self) -> Vec<String> {
        self.output_shapes.keys().cloned().collect()
    }

    fn input_shape(&self, name: &str) -> Option<TensorShape> {
        self.input_shapes.get(name).cloned()
    }

    fn output_shape(&self, name: &str) -> Option<TensorShape> {
        self.output_shapes.get(name).cloned()
    }

    fn run(&self, inputs: HashMap<String, Tensor>) -> NnResult<HashMap<String, Tensor>> {
        let mut outputs = HashMap::new();

        for (name, shape) in &self.output_shapes {
            let dims: Vec<usize> = shape.dims().to_vec();
            if dims.len() == 4 {
                outputs.insert(
                    name.clone(),
                    Tensor::zeros_4d([dims[0], dims[1], dims[2], dims[3]]),
                );
            }
        }

        Ok(outputs)
    }
}

/// 여러 백엔드를 지원하는 통합 추론 엔진
pub struct InferenceEngine<B: Backend> {
    backend: B,
    options: InferenceOptions,
    /// 추론 통계 정보
    stats: Arc<RwLock<InferenceStats>>,
}

/// 추론 성능 통계 정보
#[derive(Debug, Default, Clone)]
pub struct InferenceStats {
    /// 총 추론 횟수
    pub total_inferences: u64,
    /// 밀리초 단위의 총 추론 시간
    pub total_time_ms: f64,
    /// 평균 추론 시간
    pub avg_time_ms: f64,
    /// 최소 추론 시간
    pub min_time_ms: f64,
    /// 최대 추론 시간
    pub max_time_ms: f64,
    /// 마지막 추론 시간
    pub last_time_ms: f64,
}

impl InferenceStats {
    /// 새로운 추론 시간 기록
    pub fn record(&mut self, time_ms: f64) {
        self.total_inferences += 1;
        self.total_time_ms += time_ms;
        self.last_time_ms = time_ms;
        self.avg_time_ms = self.total_time_ms / self.total_inferences as f64;

        if self.total_inferences == 1 {
            self.min_time_ms = time_ms;
            self.max_time_ms = time_ms;
        } else {
            self.min_time_ms = self.min_time_ms.min(time_ms);
            self.max_time_ms = self.max_time_ms.max(time_ms);
        }
    }
}

impl<B: Backend> InferenceEngine<B> {
    /// 백엔드와 함께 새로운 추론 엔진 생성
    pub fn new(backend: B, options: InferenceOptions) -> Self {
        Self {
            backend,
            options,
            stats: Arc::new(RwLock::new(InferenceStats::default())),
        }
    }

    /// 백엔드 반환
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// 옵션 반환
    pub fn options(&self) -> &InferenceOptions {
        &self.options
    }

    /// GPU 사용 여부 확인
    pub fn uses_gpu(&self) -> bool {
        self.options.use_gpu && self.backend.is_available()
    }

    /// 엔진 워밍업 실행
    pub fn warmup(&self) -> NnResult<()> {
        info!("추론 엔진 워밍업 중: {}", self.backend.name());
        self.backend.warmup()
    }

    /// 단일 입력에 대해 추론 실행
    #[instrument(skip(self, input))]
    pub fn infer(&self, input: &Tensor) -> NnResult<Tensor> {
        let start = std::time::Instant::now();

        let result = self.backend.run_single(input)?;

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        debug!(elapsed_ms = %elapsed_ms, "추론 완료");

        // 통계 업데이트 (비동기 처리)
        let stats = self.stats.clone();
        tokio::spawn(async move {
            let mut stats = stats.write().await;
            stats.record(elapsed_ms);
        });

        Ok(result)
    }

    /// 이름이 지정된 입력들에 대해 추론 실행
    #[instrument(skip(self, inputs))]
    pub fn infer_named(&self, inputs: HashMap<String, Tensor>) -> NnResult<HashMap<String, Tensor>> {
        let start = std::time::Instant::now();

        let result = self.backend.run(inputs)?;

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        debug!(elapsed_ms = %elapsed_ms, "이름 지정된 추론 완료");

        Ok(result)
    }

    /// 배치 추론 실행.
    ///
    /// 모든 입력을 새로운 배치 차원으로 쌓고(stack), 단일 백엔드 호출을 실행한 뒤, 
    /// 다시 개별 텐서로 출력값을 분리(split)합니다. 
    /// stack/split 실패 시 순차 추론으로 폴백(fallback)합니다.
    pub fn infer_batch(&self, inputs: &[Tensor]) -> NnResult<Vec<Tensor>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        if inputs.len() == 1 {
            return Ok(vec![self.infer(&inputs[0])?]);
        }
        // 배치 처리 시도: stack -> 단일 호출 -> split
        match Tensor::stack(inputs) {
            Ok(batched_input) => {
                let n = inputs.len();
                let batched_output = self.backend.run_single(&batched_input)?;
                match batched_output.split(n) {
                    Ok(outputs) => Ok(outputs),
                    Err(_) => {
                        // 폴백: 순차 처리
                        inputs.iter().map(|input| self.infer(input)).collect()
                    }
                }
            }
            Err(_) => {
                // 폴백: 형태가 호환되지 않는 경우 순차 처리
                inputs.iter().map(|input| self.infer(input)).collect()
            }
        }
    }

    /// 추론 통계 정보 가져오기
    pub async fn stats(&self) -> InferenceStats {
        self.stats.read().await.clone()
    }

    /// 통계 정보 초기화
    pub async fn reset_stats(&self) {
        let mut stats = self.stats.write().await;
        *stats = InferenceStats::default();
    }

    /// 메모리 사용량 가져오기
    pub fn memory_usage(&self) -> usize {
        self.backend.memory_usage()
    }
}

/// WiFi-DensePose 추론을 위한 통합 파이프라인
pub struct WiFiDensePosePipeline<B: Backend> {
    /// 모달리티 변환기 백엔드
    translator_backend: B,
    /// DensePose 백엔드
    densepose_backend: B,
    /// 변환기 설정
    translator_config: TranslatorConfig,
    /// DensePose 설정
    densepose_config: DensePoseConfig,
    /// 추론 옵션
    options: InferenceOptions,
}

impl<B: Backend> WiFiDensePosePipeline<B> {
    /// 새로운 파이프라인 생성
    pub fn new(
        translator_backend: B,
        densepose_backend: B,
        translator_config: TranslatorConfig,
        densepose_config: DensePoseConfig,
        options: InferenceOptions,
    ) -> Self {
        Self {
            translator_backend,
            densepose_backend,
            translator_config,
            densepose_config,
            options,
        }
    }

    /// 전체 파이프라인 실행: CSI -> 시각 특징 -> DensePose
    #[instrument(skip(self, csi_input))]
    pub fn run(&self, csi_input: &Tensor) -> NnResult<DensePoseOutput> {
        // 단계 1: CSI를 시각 특징으로 변환
        let visual_features = self.translator_backend.run_single(csi_input)?;

        // 단계 2: 시각 특징에 대해 DensePose 실행
        let mut inputs = HashMap::new();
        inputs.insert("features".to_string(), visual_features);

        let outputs = self.densepose_backend.run(inputs)?;

        // 출력 추출
        let segmentation = outputs
            .get("segmentation")
            .cloned()
            .ok_or_else(|| NnError::inference("세분화(segmentation) 출력이 누락되었습니다"))?;

        let uv_coordinates = outputs
            .get("uv_coordinates")
            .cloned()
            .ok_or_else(|| NnError::inference("UV 좌표 출력이 누락되었습니다"))?;

        Ok(DensePoseOutput {
            segmentation,
            uv_coordinates,
            confidence: None,
        })
    }

    /// 변환기 설정 가져오기
    pub fn translator_config(&self) -> &TranslatorConfig {
        &self.translator_config
    }

    /// DensePose 설정 가져오기
    pub fn densepose_config(&self) -> &DensePoseConfig {
        &self.densepose_config
    }
}

/// 추론 엔진 생성을 위한 빌더
pub struct EngineBuilder {
    options: InferenceOptions,
    model_path: Option<String>,
}

impl EngineBuilder {
    /// 새로운 빌더 생성
    pub fn new() -> Self {
        Self {
            options: InferenceOptions::default(),
            model_path: None,
        }
    }

    /// 추론 옵션 설정
    pub fn options(mut self, options: InferenceOptions) -> Self {
        self.options = options;
        self
    }

    /// 모델 경로 설정
    pub fn model_path(mut self, path: impl Into<String>) -> Self {
        self.model_path = Some(path.into());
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

    /// 배치 크기 설정
    pub fn batch_size(mut self, size: usize) -> Self {
        self.options.batch_size = size;
        self
    }

    /// 스레드 수 설정
    pub fn threads(mut self, n: usize) -> Self {
        self.options.num_threads = n;
        self
    }

    /// 목(Mock) 백엔드로 빌드 (테스트용)
    pub fn build_mock(self) -> InferenceEngine<MockBackend> {
        let backend = MockBackend::new("mock")
            .with_input("input".to_string(), TensorShape::new(vec![1, 256, 64, 64]))
            .with_output("output".to_string(), TensorShape::new(vec![1, 256, 64, 64]));

        InferenceEngine::new(backend, self.options)
    }

    /// ONNX 백엔드로 빌드
    #[cfg(feature = "onnx")]
    pub fn build_onnx(self) -> NnResult<InferenceEngine<crate::onnx::OnnxBackend>> {
        let model_path = self
            .model_path
            .ok_or_else(|| NnError::config("ONNX 백엔드를 위해 모델 경로가 필요합니다"))?;

        let backend = crate::onnx::OnnxBackend::from_file(&model_path)?;
        Ok(InferenceEngine::new(backend, self.options))
    }
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_inference_options() {
        let opts = InferenceOptions::cpu().with_batch_size(4).with_threads(8);
        assert_eq!(opts.batch_size, 4);
        assert_eq!(opts.num_threads, 8);
        assert!(!opts.use_gpu);

        let gpu_opts = InferenceOptions::gpu(0);
        assert!(gpu_opts.use_gpu);
        assert_eq!(gpu_opts.gpu_device_id, 0);
    }

    #[test]
    fn test_mock_backend() {
        let backend = MockBackend::new("test")
            .with_input("input", TensorShape::new(vec![1, 3, 224, 224]))
            .with_output("output", TensorShape::new(vec![1, 1000]));

        assert_eq!(backend.name(), "test");
        assert!(backend.is_available());
        assert_eq!(backend.input_names(), vec!["input".to_string()]);
        assert_eq!(backend.output_names(), vec!["output".to_string()]);
    }
...
    #[test]
    fn test_inference_stats() {
        let mut stats = InferenceStats::default();
        stats.record(10.0);
        stats.record(20.0);
        stats.record(15.0);

        assert_eq!(stats.total_inferences, 3);
        assert_eq!(stats.min_time_ms, 10.0);
        assert_eq!(stats.max_time_ms, 20.0);
        assert_eq!(stats.avg_time_ms, 15.0);
    }

    #[tokio::test]
    async fn test_inference_engine() {
        let engine = EngineBuilder::new().build_mock();

        let input = Tensor::zeros_4d([1, 256, 64, 64]);
        let output = engine.infer(&input).unwrap();

        assert_eq!(output.shape().dims(), &[1, 256, 64, 64]);
    }
}
