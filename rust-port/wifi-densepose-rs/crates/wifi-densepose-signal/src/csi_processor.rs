//! CSI (Channel State Information) 프로세서
//!
//! 이 모듈은 사람 포즈 추정을 위해 WiFi 신호로부터 수집된 CSI 데이터를
//! 전처리하고 처리하는 기능을 제공합니다.

use chrono::{DateTime, Utc};
use ndarray::Array2;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::f64::consts::PI;
use thiserror::Error;

/// CSI 처리 중 발생할 수 있는 에러들
#[derive(Debug, Error)]
pub enum CsiProcessorError {
    /// 유효하지 않은 설정 파라미터
    #[error("유효하지 않은 설정: {0}")]
    InvalidConfig(String),

    /// 전처리 실패
    #[error("전처리 실패: {0}")]
    PreprocessingFailed(String),

    /// 특징 추출 실패
    #[error("특징 추출 실패: {0}")]
    FeatureExtractionFailed(String),

    /// 유효하지 않은 입력 데이터
    #[error("유효하지 않은 입력 데이터: {0}")]
    InvalidData(String),

    /// 처리 파이프라인 에러
    #[error("파이프라인 에러: {0}")]
    PipelineError(String),
}

/// 원시 채널 측정값을 포함하는 CSI 데이터 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsiData {
    /// 측정 시점의 타임스탬프
    pub timestamp: DateTime<Utc>,

    /// 진폭 값 (안테나 수 x 서브캐리어 수)
    pub amplitude: Array2<f64>,

    /// 라디안 단위의 위상 값 (안테나 수 x 서브캐리어 수)
    pub phase: Array2<f64>,

    /// Hz 단위의 중심 주파수
    pub frequency: f64,

    /// Hz 단위의 대역폭
    pub bandwidth: f64,

    /// 서브캐리어 수
    pub num_subcarriers: usize,

    /// 안테나 수
    pub num_antennas: usize,

    /// dB 단위의 신호 대 잡음비(SNR)
    pub snr: f64,

    /// 추가 메타데이터
    #[serde(default)]
    pub metadata: CsiMetadata,
}

/// CSI 데이터와 관련된 메타데이터
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CsiMetadata {
    /// 노이즈 필터링 적용 여부
    pub noise_filtered: bool,

    /// 윈도잉(windowing) 적용 여부
    pub windowed: bool,

    /// 정규화 적용 여부
    pub normalized: bool,

    /// 추가적인 사용자 정의 메타데이터
    #[serde(flatten)]
    pub custom: std::collections::HashMap<String, serde_json::Value>,
}

/// CsiData 생성을 위한 빌더(Builder)
#[derive(Debug, Default)]
pub struct CsiDataBuilder {
    timestamp: Option<DateTime<Utc>>,
    amplitude: Option<Array2<f64>>,
    phase: Option<Array2<f64>>,
    frequency: Option<f64>,
    bandwidth: Option<f64>,
    snr: Option<f64>,
    metadata: CsiMetadata,
}

impl CsiDataBuilder {
    /// 새로운 빌더 생성
    pub fn new() -> Self {
        Self::default()
    }

    /// 타임스탬프 설정
    pub fn timestamp(mut self, timestamp: DateTime<Utc>) -> Self {
        self.timestamp = Some(timestamp);
        self
    }

    /// 진폭 데이터 설정
    pub fn amplitude(mut self, amplitude: Array2<f64>) -> Self {
        self.amplitude = Some(amplitude);
        self
    }

    /// 위상 데이터 설정
    pub fn phase(mut self, phase: Array2<f64>) -> Self {
        self.phase = Some(phase);
        self
    }

    /// 중심 주파수 설정
    pub fn frequency(mut self, frequency: f64) -> Self {
        self.frequency = Some(frequency);
        self
    }

    /// 대역폭 설정
    pub fn bandwidth(mut self, bandwidth: f64) -> Self {
        self.bandwidth = Some(bandwidth);
        self
    }

    /// SNR 설정
    pub fn snr(mut self, snr: f64) -> Self {
        self.snr = Some(snr);
        self
    }

    /// 메타데이터 설정
    pub fn metadata(mut self, metadata: CsiMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// CsiData 객체 생성
    pub fn build(self) -> Result<CsiData, CsiProcessorError> {
        let amplitude = self
            .amplitude
            .ok_or_else(|| CsiProcessorError::InvalidData("진폭 데이터가 필요합니다".into()))?;
        let phase = self
            .phase
            .ok_or_else(|| CsiProcessorError::InvalidData("위상 데이터가 필요합니다".into()))?;

        if amplitude.shape() != phase.shape() {
            return Err(CsiProcessorError::InvalidData(
                "진폭과 위상 데이터의 형태(shape)가 일치해야 합니다".into(),
            ));
        }

        let (num_antennas, num_subcarriers) = amplitude.dim();

        Ok(CsiData {
            timestamp: self.timestamp.unwrap_or_else(Utc::now),
            amplitude,
            phase,
            frequency: self.frequency.unwrap_or(5.0e9), // 기본값 5 GHz
            bandwidth: self.bandwidth.unwrap_or(20.0e6), // 기본값 20 MHz
            num_subcarriers,
            num_antennas,
            snr: self.snr.unwrap_or(20.0),
            metadata: self.metadata,
        })
    }
}

impl CsiData {
    /// 새로운 CsiData 빌더 생성
    pub fn builder() -> CsiDataBuilder {
        CsiDataBuilder::new()
    }

    /// 복소수(Complex) CSI 값으로 변환
    pub fn to_complex(&self) -> Array2<Complex64> {
        let mut complex = Array2::zeros(self.amplitude.dim());
        for ((i, j), amp) in self.amplitude.indexed_iter() {
            let phase = self.phase[[i, j]];
            complex[[i, j]] = Complex64::from_polar(*amp, phase);
        }
        complex
    }

    /// 복소수 값으로부터 CsiData 생성
    pub fn from_complex(
        complex: &Array2<Complex64>,
        frequency: f64,
        bandwidth: f64,
    ) -> Result<Self, CsiProcessorError> {
        let (num_antennas, num_subcarriers) = complex.dim();
        let mut amplitude = Array2::zeros(complex.dim());
        let mut phase = Array2::zeros(complex.dim());

        for ((i, j), c) in complex.indexed_iter() {
            amplitude[[i, j]] = c.norm();
            phase[[i, j]] = c.arg();
        }

        Ok(Self {
            timestamp: Utc::now(),
            amplitude,
            phase,
            frequency,
            bandwidth,
            num_subcarriers,
            num_antennas,
            snr: 20.0,
            metadata: CsiMetadata::default(),
        })
    }
}

/// CSI 프로세서 설정 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsiProcessorConfig {
    /// Hz 단위의 샘플링 속도
    pub sampling_rate: f64,

    /// 처리를 위한 윈도우 크기
    pub window_size: usize,

    /// 윈도우 간 중첩 비율 (0.0 ~ 1.0)
    pub overlap: f64,

    /// dB 단위의 노이즈 임계값
    pub noise_threshold: f64,

    /// 사람 감지 임계값 (0.0 ~ 1.0)
    pub human_detection_threshold: f64,

    /// 시간적 스무딩 계수 (0.0 ~ 1.0)
    pub smoothing_factor: f64,

    /// 최대 이력(history) 저장 크기
    pub max_history_size: usize,

    /// 전처리 활성화 여부
    pub enable_preprocessing: bool,

    /// 특징 추출 활성화 여부
    pub enable_feature_extraction: bool,

    /// 사람 감지 활성화 여부
    pub enable_human_detection: bool,
}

impl Default for CsiProcessorConfig {
    fn default() -> Self {
        Self {
            sampling_rate: 1000.0,
            window_size: 256,
            overlap: 0.5,
            noise_threshold: -30.0,
            human_detection_threshold: 0.8,
            smoothing_factor: 0.9,
            max_history_size: 500,
            enable_preprocessing: true,
            enable_feature_extraction: true,
            enable_human_detection: true,
        }
    }
}

/// CsiProcessorConfig 생성을 위한 빌더
#[derive(Debug, Default)]
pub struct CsiProcessorConfigBuilder {
    config: CsiProcessorConfig,
}

impl CsiProcessorConfigBuilder {
    /// 새로운 빌더 생성
    pub fn new() -> Self {
        Self {
            config: CsiProcessorConfig::default(),
        }
    }

    /// 샘플링 속도 설정
    pub fn sampling_rate(mut self, rate: f64) -> Self {
        self.config.sampling_rate = rate;
        self
    }

    /// 윈도우 크기 설정
    pub fn window_size(mut self, size: usize) -> Self {
        self.config.window_size = size;
        self
    }

    /// 중첩 비율 설정
    pub fn overlap(mut self, overlap: f64) -> Self {
        self.config.overlap = overlap;
        self
    }

    /// 노이즈 임계값 설정
    pub fn noise_threshold(mut self, threshold: f64) -> Self {
        self.config.noise_threshold = threshold;
        self
    }

    /// 사람 감지 임계값 설정
    pub fn human_detection_threshold(mut self, threshold: f64) -> Self {
        self.config.human_detection_threshold = threshold;
        self
    }

    /// 스무딩 계수 설정
    pub fn smoothing_factor(mut self, factor: f64) -> Self {
        self.config.smoothing_factor = factor;
        self
    }

    /// 최대 이력 크기 설정
    pub fn max_history_size(mut self, size: usize) -> Self {
        self.config.max_history_size = size;
        self
    }

    /// 전처리 활성화/비활성화
    pub fn enable_preprocessing(mut self, enable: bool) -> Self {
        self.config.enable_preprocessing = enable;
        self
    }

    /// 특징 추출 활성화/비활성화
    pub fn enable_feature_extraction(mut self, enable: bool) -> Self {
        self.config.enable_feature_extraction = enable;
        self
    }

    /// 사람 감지 활성화/비활성화
    pub fn enable_human_detection(mut self, enable: bool) -> Self {
        self.config.enable_human_detection = enable;
        self
    }

    /// 설정 객체 생성
    pub fn build(self) -> CsiProcessorConfig {
        self.config
    }
}

impl CsiProcessorConfig {
    /// 새로운 설정 빌더 생성
    pub fn builder() -> CsiProcessorConfigBuilder {
        CsiProcessorConfigBuilder::new()
    }

    /// 설정값의 유효성 검사
    pub fn validate(&self) -> Result<(), CsiProcessorError> {
        if self.sampling_rate <= 0.0 {
            return Err(CsiProcessorError::InvalidConfig(
                "샘플링 속도(sampling_rate)는 양수여야 합니다".into(),
            ));
        }

        if self.window_size == 0 {
            return Err(CsiProcessorError::InvalidConfig(
                "윈도우 크기(window_size)는 양수여야 합니다".into(),
            ));
        }

        if !(0.0..1.0).contains(&self.overlap) {
            return Err(CsiProcessorError::InvalidConfig(
                "중첩 비율(overlap)은 0과 1 사이여야 합니다".into(),
            ));
        }

        Ok(())
    }
}

/// 원시 CSI 데이터를 정제하고 준비하기 위한 CSI 전처리기
#[derive(Debug)]
pub struct CsiPreprocessor {
    noise_threshold: f64,
}

impl CsiPreprocessor {
    /// 새로운 전처리기 생성
    pub fn new(noise_threshold: f64) -> Self {
        Self { noise_threshold }
    }

    /// 진폭 임계값을 기반으로 CSI 데이터에서 노이즈 제거
    pub fn remove_noise(&self, csi_data: &CsiData) -> Result<CsiData, CsiProcessorError> {
        // 진폭을 dB로 변환
        let amplitude_db = csi_data.amplitude.mapv(|a| 20.0 * (a + 1e-12).log10());

        // 노이즈 마스크 생성
        let noise_mask = amplitude_db.mapv(|db| db > self.noise_threshold);

        // 진폭에 마스크 적용
        let mut filtered_amplitude = csi_data.amplitude.clone();
        for ((i, j), &mask) in noise_mask.indexed_iter() {
            if !mask {
                filtered_amplitude[[i, j]] = 0.0;
            }
        }

        let mut metadata = csi_data.metadata.clone();
        metadata.noise_filtered = true;

        Ok(CsiData {
            timestamp: csi_data.timestamp,
            amplitude: filtered_amplitude,
            phase: csi_data.phase.clone(),
            frequency: csi_data.frequency,
            bandwidth: csi_data.bandwidth,
            num_subcarriers: csi_data.num_subcarriers,
            num_antennas: csi_data.num_antennas,
            snr: csi_data.snr,
            metadata,
        })
    }

    /// 스펙트럼 누설(leakage)을 줄이기 위해 해밍(Hamming) 윈도우 적용
    pub fn apply_windowing(&self, csi_data: &CsiData) -> Result<CsiData, CsiProcessorError> {
        let n = csi_data.num_subcarriers;
        let window = Self::hamming_window(n);

        // 각 안테나의 진폭에 윈도우 적용
        let mut windowed_amplitude = csi_data.amplitude.clone();
        for mut row in windowed_amplitude.rows_mut() {
            for (i, val) in row.iter_mut().enumerate() {
                *val *= window[i];
            }
        }

        let mut metadata = csi_data.metadata.clone();
        metadata.windowed = true;

        Ok(CsiData {
            timestamp: csi_data.timestamp,
            amplitude: windowed_amplitude,
            phase: csi_data.phase.clone(),
            frequency: csi_data.frequency,
            bandwidth: csi_data.bandwidth,
            num_subcarriers: csi_data.num_subcarriers,
            num_antennas: csi_data.num_antennas,
            snr: csi_data.snr,
            metadata,
        })
    }

    /// 진폭 값을 단위 분산(unit variance)으로 정규화
    pub fn normalize_amplitude(&self, csi_data: &CsiData) -> Result<CsiData, CsiProcessorError> {
        let std_dev = self.calculate_std(&csi_data.amplitude);
        let normalized_amplitude = csi_data.amplitude.mapv(|a| a / (std_dev + 1e-12));

        let mut metadata = csi_data.metadata.clone();
        metadata.normalized = true;

        Ok(CsiData {
            timestamp: csi_data.timestamp,
            amplitude: normalized_amplitude,
            phase: csi_data.phase.clone(),
            frequency: csi_data.frequency,
            bandwidth: csi_data.bandwidth,
            num_subcarriers: csi_data.num_subcarriers,
            num_antennas: csi_data.num_antennas,
            snr: csi_data.snr,
            metadata,
        })
    }

    /// 해밍 윈도우 생성
    fn hamming_window(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
            .collect()
    }

    /// 표준편차 계산
    fn calculate_std(&self, arr: &Array2<f64>) -> f64 {
        let mean = arr.mean().unwrap_or(0.0);
        let variance = arr.mapv(|x| (x - mean).powi(2)).mean().unwrap_or(0.0);
        variance.sqrt()
    }
}

/// CSI 처리 관련 통계 구조체
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProcessingStatistics {
    /// 처리된 총 샘플 수
    pub total_processed: usize,

    /// 발생한 처리 에러 수
    pub processing_errors: usize,

    /// 사람 감지 횟수
    pub human_detections: usize,

    /// 현재 이력 크기
    pub history_size: usize,
}

impl ProcessingStatistics {
    /// 에러율 계산
    pub fn error_rate(&self) -> f64 {
        if self.total_processed > 0 {
            self.processing_errors as f64 / self.total_processed as f64
        } else {
            0.0
        }
    }

    /// 감지율 계산
    pub fn detection_rate(&self) -> f64 {
        if self.total_processed > 0 {
            self.human_detections as f64 / self.total_processed as f64
        } else {
            0.0
        }
    }
}

/// WiFi-DensePose를 위한 메인 CSI 프로세서
#[derive(Debug)]
pub struct CsiProcessor {
    config: CsiProcessorConfig,
    preprocessor: CsiPreprocessor,
    history: VecDeque<CsiData>,
    previous_detection_confidence: f64,
    statistics: ProcessingStatistics,
}

impl CsiProcessor {
    /// 새로운 CSI 프로세서 생성
    pub fn new(config: CsiProcessorConfig) -> Result<Self, CsiProcessorError> {
        config.validate()?;

        let preprocessor = CsiPreprocessor::new(config.noise_threshold);

        Ok(Self {
            history: VecDeque::with_capacity(config.max_history_size),
            config,
            preprocessor,
            previous_detection_confidence: 0.0,
            statistics: ProcessingStatistics::default(),
        })
    }

    /// 설정값 가져오기
    pub fn config(&self) -> &CsiProcessorConfig {
        &self.config
    }

    /// CSI 데이터 전처리
    pub fn preprocess(&self, csi_data: &CsiData) -> Result<CsiData, CsiProcessorError> {
        if !self.config.enable_preprocessing {
            return Ok(csi_data.clone());
        }

        // 노이즈 제거
        let cleaned = self.preprocessor.remove_noise(csi_data)?;

        // 윈도잉 적용
        let windowed = self.preprocessor.apply_windowing(&cleaned)?;

        // 진폭 정규화
        let normalized = self.preprocessor.normalize_amplitude(&windowed)?;

        Ok(normalized)
    }

    /// CSI 데이터를 이력에 추가
    pub fn add_to_history(&mut self, csi_data: CsiData) {
        if self.history.len() >= self.config.max_history_size {
            self.history.pop_front();
        }
        self.history.push_back(csi_data);
        self.statistics.history_size = self.history.len();
    }

    /// 이력 초기화
    pub fn clear_history(&mut self) {
        self.history.clear();
        self.statistics.history_size = 0;
    }

    /// 최근 이력 데이터 가져오기
    pub fn get_recent_history(&self, count: usize) -> Vec<&CsiData> {
        let len = self.history.len();
        if count >= len {
            self.history.iter().collect()
        } else {
            self.history.iter().skip(len - count).collect()
        }
    }

    /// 이력 데이터 길이 확인
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// 시간적 스무딩 적용 (지수 이동 평균)
    pub fn apply_temporal_smoothing(&mut self, raw_confidence: f64) -> f64 {
        let smoothed = self.config.smoothing_factor * self.previous_detection_confidence
            + (1.0 - self.config.smoothing_factor) * raw_confidence;
        self.previous_detection_confidence = smoothed;
        smoothed
    }

    /// 처리 통계 가져오기
    pub fn get_statistics(&self) -> &ProcessingStatistics {
        &self.statistics
    }

    /// 통계 초기화
    pub fn reset_statistics(&mut self) {
        self.statistics = ProcessingStatistics::default();
    }

    /// 총 처리 횟수 증가
    pub fn increment_processed(&mut self) {
        self.statistics.total_processed += 1;
    }

    /// 에러 횟수 증가
    pub fn increment_errors(&mut self) {
        self.statistics.processing_errors += 1;
    }

    /// 사람 감지 횟수 증가
    pub fn increment_detections(&mut self) {
        self.statistics.human_detections += 1;
    }

    /// 이전 감지 신뢰도 가져오기
    pub fn previous_confidence(&self) -> f64 {
        self.previous_detection_confidence
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn create_test_csi_data() -> CsiData {
        let amplitude = Array2::from_shape_fn((4, 64), |(i, j)| {
            1.0 + 0.1 * ((i + j) as f64).sin()
        });
        let phase = Array2::from_shape_fn((4, 64), |(i, j)| {
            0.5 * ((i + j) as f64 * 0.1).sin()
        });

        CsiData::builder()
            .amplitude(amplitude)
            .phase(phase)
            .frequency(5.0e9)
            .bandwidth(20.0e6)
            .snr(25.0)
            .build()
            .unwrap()
    }

    #[test]
    fn test_config_validation() {
        let config = CsiProcessorConfig::builder()
            .sampling_rate(1000.0)
            .window_size(256)
            .overlap(0.5)
            .build();

        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_invalid_config() {
        let config = CsiProcessorConfig::builder()
            .sampling_rate(-100.0)
            .build();

        assert!(config.validate().is_err());
    }

    #[test]
    fn test_csi_processor_creation() {
        let config = CsiProcessorConfig::default();
        let processor = CsiProcessor::new(config);
        assert!(processor.is_ok());
    }

    #[test]
    fn test_preprocessing() {
        let config = CsiProcessorConfig::default();
        let processor = CsiProcessor::new(config).unwrap();
        let csi_data = create_test_csi_data();

        let result = processor.preprocess(&csi_data);
        assert!(result.is_ok());

        let preprocessed = result.unwrap();
        assert!(preprocessed.metadata.noise_filtered);
        assert!(preprocessed.metadata.windowed);
        assert!(preprocessed.metadata.normalized);
    }

    #[test]
    fn test_history_management() {
        let config = CsiProcessorConfig::builder()
            .max_history_size(5)
            .build();
        let mut processor = CsiProcessor::new(config).unwrap();

        for _ in 0..10 {
            let csi_data = create_test_csi_data();
            processor.add_to_history(csi_data);
        }

        assert_eq!(processor.history_len(), 5);
    }

    #[test]
    fn test_temporal_smoothing() {
        let config = CsiProcessorConfig::builder()
            .smoothing_factor(0.9)
            .build();
        let mut processor = CsiProcessor::new(config).unwrap();

        let smoothed1 = processor.apply_temporal_smoothing(1.0);
        assert!((smoothed1 - 0.1).abs() < 1e-6);

        let smoothed2 = processor.apply_temporal_smoothing(1.0);
        assert!(smoothed2 > smoothed1);
    }

    #[test]
    fn test_csi_data_builder() {
        let amplitude = Array2::ones((4, 64));
        let phase = Array2::zeros((4, 64));

        let csi_data = CsiData::builder()
            .amplitude(amplitude)
            .phase(phase)
            .frequency(2.4e9)
            .bandwidth(40.0e6)
            .snr(30.0)
            .build();

        assert!(csi_data.is_ok());
        let data = csi_data.unwrap();
        assert_eq!(data.num_antennas, 4);
        assert_eq!(data.num_subcarriers, 64);
    }

    #[test]
    fn test_complex_conversion() {
        let csi_data = create_test_csi_data();
        let complex = csi_data.to_complex();

        assert_eq!(complex.dim(), (4, 64));

        for ((i, j), c) in complex.indexed_iter() {
            let expected_amp = csi_data.amplitude[[i, j]];
            let expected_phase = csi_data.phase[[i, j]];
            let c_val: num_complex::Complex64 = *c;
            assert!((c_val.norm() - expected_amp).abs() < 1e-10);
            assert!((c_val.arg() - expected_phase).abs() < 1e-10);
        }
    }

    #[test]
    fn test_hamming_window() {
        let window = CsiPreprocessor::hamming_window(64);
        assert_eq!(window.len(), 64);

        // 해밍 윈도우는 대칭이어야 함
        for i in 0..32 {
            assert!((window[i] - window[63 - i]).abs() < 1e-10);
        }

        // 처음과 마지막 값은 약 0.08이어야 함
        assert!((window[0] - 0.08).abs() < 0.01);
    }
}
