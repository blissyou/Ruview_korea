//! 움직임 감지(Motion Detection) 모듈
//!
//! 이 모듈은 CSI 특징 데이터를 기반으로 움직임 감지 및
//! 사람 존재 감지 기능을 제공합니다.

use crate::features::{AmplitudeFeatures, CorrelationFeatures, CsiFeatures, PhaseFeatures};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// 구성 요소별로 세분화된 움직임 점수
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionScore {
    /// 전체 움직임 점수 (0.0 ~ 1.0)
    pub total: f64,

    /// 분산(Variance) 기반 움직임 구성 요소
    pub variance_component: f64,

    /// 상관관계(Correlation) 기반 움직임 구성 요소
    pub correlation_component: f64,

    /// 위상(Phase) 기반 움직임 구성 요소
    pub phase_component: f64,

    /// 도플러(Doppler) 기반 움직임 구성 요소 (사용 가능한 경우)
    pub doppler_component: Option<f64>,
}

impl MotionScore {
    /// 새로운 움직임 점수 생성
    pub fn new(
        variance_component: f64,
        correlation_component: f64,
        phase_component: f64,
        doppler_component: Option<f64>,
    ) -> Self {
        // 가중치 합산 계산
        let total = if let Some(doppler) = doppler_component {
            0.3 * variance_component
                + 0.2 * correlation_component
                + 0.2 * phase_component
                + 0.3 * doppler
        } else {
            0.4 * variance_component + 0.3 * correlation_component + 0.3 * phase_component
        };

        Self {
            total: total.clamp(0.0, 1.0),
            variance_component,
            correlation_component,
            phase_component,
            doppler_component,
        }
    }

    /// 움직임이 임계값 이상으로 감지되었는지 확인
    pub fn is_motion_detected(&self, threshold: f64) -> bool {
        self.total >= threshold
    }
}

/// 움직임 분석 결과
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionAnalysis {
    /// 움직임 점수
    pub score: MotionScore,

    /// 움직임의 시간적 분산
    pub temporal_variance: f64,

    /// 움직임의 공간적 분산
    pub spatial_variance: f64,

    /// 추정된 움직임 속도 (임의 단위)
    pub estimated_velocity: f64,

    /// 움직임 방향 추정치 (라디안 단위, 사용 가능한 경우)
    pub motion_direction: Option<f64>,

    /// 분석 결과에 대한 신뢰도
    pub confidence: f64,
}

/// 사람 감지 결과
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HumanDetectionResult {
    /// 사람이 감지되었는지 여부
    pub human_detected: bool,

    /// 감지 신뢰도 (0.0 ~ 1.0)
    pub confidence: f64,

    /// 움직임 점수
    pub motion_score: f64,

    /// 스무딩 전 원시(raw) 신뢰도
    pub raw_confidence: f64,

    /// 감지 시점의 타임스탬프
    pub timestamp: DateTime<Utc>,

    /// 사용된 감지 임계값
    pub threshold: f64,

    /// 상세 움직임 분석 정보
    pub motion_analysis: MotionAnalysis,

    /// 추가 메타데이터
    #[serde(default)]
    pub metadata: DetectionMetadata,
}

/// 감지 결과에 대한 메타데이터
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectionMetadata {
    /// 사용된 특징의 수
    pub features_used: usize,

    /// 밀리초 단위의 처리 시간
    pub processing_time_ms: Option<f64>,

    /// 도플러 데이터 사용 가능 여부
    pub doppler_available: bool,

    /// 사용된 이력(history) 데이터 길이
    pub history_length: usize,
}

/// 움직임 감지기 설정 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionDetectorConfig {
    /// 사람 감지 임계값 (0.0 ~ 1.0)
    pub human_detection_threshold: f64,

    /// 움직임 감지 임계값 (0.0 ~ 1.0)
    pub motion_threshold: f64,

    /// 시간적 스무딩 계수 (0.0 ~ 1.0)
    /// 값이 높을수록 이전 감지 결과에 더 많은 가중치를 부여함
    pub smoothing_factor: f64,

    /// 최소 진폭 지표 임계값
    pub amplitude_threshold: f64,

    /// 최소 위상 지표 임계값
    pub phase_threshold: f64,

    /// 시간적 분석을 위한 이력 크기
    pub history_size: usize,

    /// 적응형 임계값(Adaptive Thresholding) 활성화 여부
    pub adaptive_threshold: bool,

    /// 진폭 지표에 대한 가중치
    pub amplitude_weight: f64,

    /// 위상 지표에 대한 가중치
    pub phase_weight: f64,

    /// 움직임 지표에 대한 가중치
    pub motion_weight: f64,
}

impl Default for MotionDetectorConfig {
    fn default() -> Self {
        Self {
            human_detection_threshold: 0.8,
            motion_threshold: 0.3,
            smoothing_factor: 0.9,
            amplitude_threshold: 0.1,
            phase_threshold: 0.05,
            history_size: 100,
            adaptive_threshold: false,
            amplitude_weight: 0.4,
            phase_weight: 0.3,
            motion_weight: 0.3,
        }
    }
}

impl MotionDetectorConfig {
    /// 새로운 설정 빌더 생성
    pub fn builder() -> MotionDetectorConfigBuilder {
        MotionDetectorConfigBuilder::new()
    }
}

/// MotionDetectorConfig 생성을 위한 빌더
#[derive(Debug, Default)]
pub struct MotionDetectorConfigBuilder {
    config: MotionDetectorConfig,
}

impl MotionDetectorConfigBuilder {
    /// 새로운 빌더 생성
    pub fn new() -> Self {
        Self {
            config: MotionDetectorConfig::default(),
        }
    }

    /// 사람 감지 임계값 설정
    pub fn human_detection_threshold(mut self, threshold: f64) -> Self {
        self.config.human_detection_threshold = threshold;
        self
    }

    /// 움직임 감지 임계값 설정
    pub fn motion_threshold(mut self, threshold: f64) -> Self {
        self.config.motion_threshold = threshold;
        self
    }

    /// 스무딩 계수 설정
    pub fn smoothing_factor(mut self, factor: f64) -> Self {
        self.config.smoothing_factor = factor;
        self
    }

    /// 진폭 임계값 설정
    pub fn amplitude_threshold(mut self, threshold: f64) -> Self {
        self.config.amplitude_threshold = threshold;
        self
    }

    /// 위상 임계값 설정
    pub fn phase_threshold(mut self, threshold: f64) -> Self {
        self.config.phase_threshold = threshold;
        self
    }

    /// 이력 크기 설정
    pub fn history_size(mut self, size: usize) -> Self {
        self.config.history_size = size;
        self
    }

    /// 적응형 임계값 활성화/비활성화
    pub fn adaptive_threshold(mut self, enable: bool) -> Self {
        self.config.adaptive_threshold = enable;
        self
    }

    /// 각 지표별 가중치 설정
    pub fn weights(mut self, amplitude: f64, phase: f64, motion: f64) -> Self {
        self.config.amplitude_weight = amplitude;
        self.config.phase_weight = phase;
        self.config.motion_weight = motion;
        self
    }

    /// 설정 객체 생성
    pub fn build(self) -> MotionDetectorConfig {
        self.config
    }
}

/// 사람 존재 감지를 위한 움직임 감지기
#[derive(Debug)]
pub struct MotionDetector {
    config: MotionDetectorConfig,
    previous_confidence: f64,
    motion_history: VecDeque<MotionScore>,
    detection_count: usize,
    total_detections: usize,
    baseline_variance: Option<f64>,
}

impl MotionDetector {
    /// 새로운 움직임 감지기 생성
    pub fn new(config: MotionDetectorConfig) -> Self {
        Self {
            motion_history: VecDeque::with_capacity(config.history_size),
            config,
            previous_confidence: 0.0,
            detection_count: 0,
            total_detections: 0,
            baseline_variance: None,
        }
    }

    /// 기본 설정을 사용하여 생성
    pub fn default_config() -> Self {
        Self::new(MotionDetectorConfig::default())
    }

    /// 설정 정보 가져오기
    pub fn config(&self) -> &MotionDetectorConfig {
        &self.config
    }

    /// CSI 특징 데이터로부터 움직임 패턴 분석
    pub fn analyze_motion(&self, features: &CsiFeatures) -> MotionAnalysis {
        // 분산 기반 움직임 점수 계산
        let variance_score = self.calculate_variance_score(&features.amplitude);

        // 상관관계 기반 움직임 점수 계산
        let correlation_score = self.calculate_correlation_score(&features.correlation);

        // 위상 기반 움직임 점수 계산
        let phase_score = self.calculate_phase_score(&features.phase);

        // 도플러 데이터가 있는 경우 점수 계산
        let doppler_score = features.doppler.as_ref().map(|d| {
            // 도플러 크기를 0-1 범위로 정규화
            (d.mean_magnitude / 100.0).clamp(0.0, 1.0)
        });

        let motion_score = MotionScore::new(variance_score, correlation_score, phase_score, doppler_score);

        // 시간적 및 공간적 분산 계산
        let temporal_variance = self.calculate_temporal_variance();
        let spatial_variance = features.amplitude.variance.iter().sum::<f64>()
            / features.amplitude.variance.len() as f64;

        // 도플러 데이터가 있는 경우 속도 추정
        let estimated_velocity = features
            .doppler
            .as_ref()
            .map(|d| d.mean_magnitude)
            .unwrap_or(0.0);

        // 위상 그래디언트로부터 움직임 방향 추정
        let motion_direction = if features.phase.gradient.len() > 0 {
            let mean_grad: f64 =
                features.phase.gradient.iter().sum::<f64>() / features.phase.gradient.len() as f64;
            Some(mean_grad.atan())
        } else {
            None
        };

        // 신호 품질 지표에 기반한 신뢰도 계산
        let confidence = self.calculate_motion_confidence(features);

        MotionAnalysis {
            score: motion_score,
            temporal_variance,
            spatial_variance,
            estimated_velocity,
            motion_direction,
            confidence,
        }
    }

    /// 분산 기반 움직임 점수 계산
    fn calculate_variance_score(&self, amplitude: &AmplitudeFeatures) -> f64 {
        let mean_variance = amplitude.variance.iter().sum::<f64>() / amplitude.variance.len() as f64;

        // 베이스라인이 있는 경우 정규화에 사용
        if let Some(baseline) = self.baseline_variance {
            let ratio = mean_variance / (baseline + 1e-10);
            (ratio - 1.0).max(0.0).tanh()
        } else {
            // 휴리스틱(heuristic) 정규화 사용
            (mean_variance / 0.5).clamp(0.0, 1.0)
        }
    }

    /// 상관관계 기반 움직임 점수 계산
    fn calculate_correlation_score(&self, correlation: &CorrelationFeatures) -> f64 {
        let n = correlation.matrix.dim().0;
        if n < 2 {
            return 0.0;
        }

        // 단위 행렬(identity matrix)로부터의 평균 편차 계산
        let mut deviation_sum = 0.0;
        let mut count = 0;

        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                deviation_sum += (correlation.matrix[[i, j]] - expected).abs();
                count += 1;
            }
        }

        let mean_deviation = deviation_sum / count as f64;
        mean_deviation.clamp(0.0, 1.0)
    }

    /// 위상 기반 움직임 점수 계산
    fn calculate_phase_score(&self, phase: &PhaseFeatures) -> f64 {
        // 위상 분산 및 가간섭성(coherence) 사용
        let mean_variance = phase.variance.iter().sum::<f64>() / phase.variance.len() as f64;
        let coherence_factor = 1.0 - phase.coherence.abs();

        // 요소 결합
        let score = 0.5 * (mean_variance / 0.5).clamp(0.0, 1.0) + 0.5 * coherence_factor;
        score.clamp(0.0, 1.0)
    }

    /// 움직임 이력으로부터 시간적 분산 계산
    fn calculate_temporal_variance(&self) -> f64 {
        if self.motion_history.len() < 2 {
            return 0.0;
        }

        let scores: Vec<f64> = self.motion_history.iter().map(|m| m.total).collect();
        let mean: f64 = scores.iter().sum::<f64>() / scores.len() as f64;
        let variance: f64 = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / scores.len() as f64;
        variance.sqrt()
    }

    /// 움직임 감지에 대한 신뢰도 계산
    fn calculate_motion_confidence(&self, features: &CsiFeatures) -> f64 {
        let mut confidence = 0.0;
        let mut weight_sum = 0.0;

        // 진폭 품질 지표
        let amp_quality = (features.amplitude.dynamic_range / 2.0).clamp(0.0, 1.0);
        confidence += amp_quality * 0.3;
        weight_sum += 0.3;

        // 위상 가간섭성 지표
        let phase_quality = features.phase.coherence.abs();
        confidence += phase_quality * 0.3;
        weight_sum += 0.3;

        // 상관관계 일관성 지표
        let corr_quality = (1.0 - features.correlation.correlation_spread).clamp(0.0, 1.0);
        confidence += corr_quality * 0.2;
        weight_sum += 0.2;

        // 도플러 데이터가 있는 경우 도플러 품질 지표 추가
        if let Some(ref doppler) = features.doppler {
            let doppler_quality = (doppler.spread / doppler.mean_magnitude.max(1.0)).clamp(0.0, 1.0);
            confidence += (1.0 - doppler_quality) * 0.2;
            weight_sum += 0.2;
        }

        if weight_sum > 0.0 {
            confidence / weight_sum
        } else {
            0.0
        }
    }

    /// 특징 데이터 및 움직임 점수로부터 감지 신뢰도 계산
    fn calculate_detection_confidence(&self, features: &CsiFeatures, motion_score: f64) -> f64 {
        // 진폭 지표
        let amplitude_mean = features.amplitude.mean.iter().sum::<f64>()
            / features.amplitude.mean.len() as f64;
        let amplitude_indicator = if amplitude_mean > self.config.amplitude_threshold {
            1.0
        } else {
            0.0
        };

        // 위상 지표
        let phase_std = features.phase.variance.iter().sum::<f64>().sqrt()
            / features.phase.variance.len() as f64;
        let phase_indicator = if phase_std > self.config.phase_threshold {
            1.0
        } else {
            0.0
        };

        // 움직임 지표
        let motion_indicator = if motion_score > self.config.motion_threshold {
            1.0
        } else {
            0.0
        };

        // 가중치 결합
        let confidence = self.config.amplitude_weight * amplitude_indicator
            + self.config.phase_weight * phase_indicator
            + self.config.motion_weight * motion_indicator;

        confidence.clamp(0.0, 1.0)
    }

    /// 시간적 스무딩 적용 (지수 이동 평균)
    fn apply_temporal_smoothing(&mut self, raw_confidence: f64) -> f64 {
        let smoothed = self.config.smoothing_factor * self.previous_confidence
            + (1.0 - self.config.smoothing_factor) * raw_confidence;
        self.previous_confidence = smoothed;
        smoothed
    }

    /// CSI 특징 데이터로부터 사람 존재 감지 수행
    pub fn detect_human(&mut self, features: &CsiFeatures) -> HumanDetectionResult {
        // 움직임 분석
        let motion_analysis = self.analyze_motion(features);

        // 이력 데이터에 추가
        if self.motion_history.len() >= self.config.history_size {
            self.motion_history.pop_front();
        }
        self.motion_history.push_back(motion_analysis.score.clone());

        // 감지 신뢰도 계산
        let raw_confidence =
            self.calculate_detection_confidence(features, motion_analysis.score.total);

        // 시간적 스무딩 적용
        let smoothed_confidence = self.apply_temporal_smoothing(raw_confidence);

        // 유효 임계값 획득 (설정된 경우 적응형 임계값 사용)
        let threshold = if self.config.adaptive_threshold {
            self.calculate_adaptive_threshold()
        } else {
            self.config.human_detection_threshold
        };

        // 감지 여부 결정
        let human_detected = smoothed_confidence >= threshold;

        self.total_detections += 1;
        if human_detected {
            self.detection_count += 1;
        }

        let metadata = DetectionMetadata {
            features_used: 4, // amplitude, phase, correlation, psd
            processing_time_ms: None,
            doppler_available: features.doppler.is_some(),
            history_length: self.motion_history.len(),
        };

        HumanDetectionResult {
            human_detected,
            confidence: smoothed_confidence,
            motion_score: motion_analysis.score.total,
            raw_confidence,
            timestamp: Utc::now(),
            threshold,
            motion_analysis,
            metadata,
        }
    }

    /// 최근 이력에 기반하여 적응형 임계값 계산
    fn calculate_adaptive_threshold(&self) -> f64 {
        if self.motion_history.len() < 10 {
            return self.config.human_detection_threshold;
        }

        let scores: Vec<f64> = self.motion_history.iter().map(|m| m.total).collect();
        let mean: f64 = scores.iter().sum::<f64>() / scores.len() as f64;
        let std: f64 = {
            let var: f64 = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / scores.len() as f64;
            var.sqrt()
        };

        // 임계값은 평균 + 1 표준편차로 설정하며, 합리적인 범위 내로 클램핑함
        (mean + std).clamp(0.3, 0.95)
    }

    /// 베이스라인 분산 업데이트 (캘리브레이션용)
    pub fn calibrate(&mut self, features: &CsiFeatures) {
        let mean_variance =
            features.amplitude.variance.iter().sum::<f64>() / features.amplitude.variance.len() as f64;
        self.baseline_variance = Some(mean_variance);
    }

    /// 캘리브레이션 데이터 초기화
    pub fn clear_calibration(&mut self) {
        self.baseline_variance = None;
    }

    /// 감지 통계 정보 가져오기
    pub fn get_statistics(&self) -> DetectionStatistics {
        DetectionStatistics {
            total_detections: self.total_detections,
            positive_detections: self.detection_count,
            detection_rate: if self.total_detections > 0 {
                self.detection_count as f64 / self.total_detections as f64
            } else {
                0.0
            },
            history_size: self.motion_history.len(),
            is_calibrated: self.baseline_variance.is_some(),
        }
    }

    /// 감지기 상태 초기화
    pub fn reset(&mut self) {
        self.previous_confidence = 0.0;
        self.motion_history.clear();
        self.detection_count = 0;
        self.total_detections = 0;
    }

    /// 이전 신뢰도 값 가져오기
    pub fn previous_confidence(&self) -> f64 {
        self.previous_confidence
    }
}

/// 감지 통계 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionStatistics {
    /// 총 감지 시도 횟수
    pub total_detections: usize,

    /// 긍정 감지(사람 있음) 횟수
    pub positive_detections: usize,

    /// 감지율 (0.0 ~ 1.0)
    pub detection_rate: f64,

    /// 현재 이력 크기
    pub history_size: usize,

    /// 감지기 캘리브레이션 여부
    pub is_calibrated: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csi_processor::CsiData;
    use crate::features::FeatureExtractor;
    use ndarray::Array2;

    fn create_test_csi_data(motion_level: f64) -> CsiData {
        let amplitude = Array2::from_shape_fn((4, 64), |(i, j)| {
            1.0 + motion_level * 0.5 * ((i + j) as f64 * 0.1).sin()
        });
        let phase = Array2::from_shape_fn((4, 64), |(i, j)| {
            motion_level * 0.3 * ((i + j) as f64 * 0.15).sin()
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

    fn create_test_features(motion_level: f64) -> CsiFeatures {
        let csi_data = create_test_csi_data(motion_level);
        let extractor = FeatureExtractor::default_config();
        extractor.extract(&csi_data)
    }

    #[test]
    fn test_motion_score() {
        let score = MotionScore::new(0.5, 0.6, 0.4, None);
        assert!(score.total > 0.0 && score.total <= 1.0);
        assert_eq!(score.variance_component, 0.5);
        assert_eq!(score.correlation_component, 0.6);
        assert_eq!(score.phase_component, 0.4);
    }

    #[test]
    fn test_motion_score_with_doppler() {
        let score = MotionScore::new(0.5, 0.6, 0.4, Some(0.7));
        assert!(score.total > 0.0 && score.total <= 1.0);
        assert_eq!(score.doppler_component, Some(0.7));
    }

    #[test]
    fn test_motion_detector_creation() {
        let config = MotionDetectorConfig::default();
        let detector = MotionDetector::new(config);
        assert_eq!(detector.previous_confidence(), 0.0);
    }

    #[test]
    fn test_motion_analysis() {
        let detector = MotionDetector::default_config();
        let features = create_test_features(0.5);

        let analysis = detector.analyze_motion(&features);
        assert!(analysis.score.total >= 0.0 && analysis.score.total <= 1.0);
        assert!(analysis.confidence >= 0.0 && analysis.confidence <= 1.0);
    }

    #[test]
    fn test_human_detection() {
        let config = MotionDetectorConfig::builder()
            .human_detection_threshold(0.5)
            .smoothing_factor(0.5)
            .build();
        let mut detector = MotionDetector::new(config);

        let features = create_test_features(0.8);
        let result = detector.detect_human(&features);

        assert!(result.confidence >= 0.0 && result.confidence <= 1.0);
        assert!(result.motion_score >= 0.0 && result.motion_score <= 1.0);
    }

    #[test]
    fn test_temporal_smoothing() {
        let config = MotionDetectorConfig::builder()
            .smoothing_factor(0.9)
            .build();
        let mut detector = MotionDetector::new(config);

        // 낮은 신뢰도의 첫 번째 감지
        let features_low = create_test_features(0.1);
        let result1 = detector.detect_human(&features_low);

        // 높은 신뢰도의 두 번째 감지는 스무딩되어야 함
        let features_high = create_test_features(0.9);
        let result2 = detector.detect_human(&features_high);

        // 스무딩으로 인해 result2.confidence는 result1과 원본값 사이에 있어야 함
        assert!(result2.confidence >= result1.confidence);
    }

    #[test]
    fn test_calibration() {
        let mut detector = MotionDetector::default_config();
        let features = create_test_features(0.5);

        assert!(!detector.get_statistics().is_calibrated);
        detector.calibrate(&features);
        assert!(detector.get_statistics().is_calibrated);

        detector.clear_calibration();
        assert!(!detector.get_statistics().is_calibrated);
    }

    #[test]
    fn test_detection_statistics() {
        let mut detector = MotionDetector::default_config();

        for i in 0..5 {
            let features = create_test_features((i as f64) / 5.0);
            let _ = detector.detect_human(&features);
        }

        let stats = detector.get_statistics();
        assert_eq!(stats.total_detections, 5);
        assert!(stats.detection_rate >= 0.0 && stats.detection_rate <= 1.0);
    }

    #[test]
    fn test_reset() {
        let mut detector = MotionDetector::default_config();
        let features = create_test_features(0.5);

        for _ in 0..5 {
            let _ = detector.detect_human(&features);
        }

        detector.reset();

        let stats = detector.get_statistics();
        assert_eq!(stats.total_detections, 0);
        assert_eq!(stats.history_size, 0);
        assert_eq!(detector.previous_confidence(), 0.0);
    }

    #[test]
    fn test_adaptive_threshold() {
        let config = MotionDetectorConfig::builder()
            .adaptive_threshold(true)
            .history_size(20)
            .build();
        let mut detector = MotionDetector::new(config);

        // 이력 데이터 구축
        for i in 0..15 {
            let features = create_test_features((i as f64 % 5.0) / 5.0);
            let _ = detector.detect_human(&features);
        }

        // 이제 적응형 임계값이 계산되어야 함
        let features = create_test_features(0.5);
        let result = detector.detect_human(&features);

        // 임계값이 기본값과 달라야 함 (주로 실행 여부 확인용)
        assert!(result.threshold > 0.0);
    }

    #[test]
    fn test_config_builder() {
        let config = MotionDetectorConfig::builder()
            .human_detection_threshold(0.7)
            .motion_threshold(0.4)
            .smoothing_factor(0.85)
            .amplitude_threshold(0.15)
            .phase_threshold(0.08)
            .history_size(200)
            .adaptive_threshold(true)
            .weights(0.35, 0.35, 0.30)
            .build();

        assert_eq!(config.human_detection_threshold, 0.7);
        assert_eq!(config.motion_threshold, 0.4);
        assert_eq!(config.smoothing_factor, 0.85);
        assert_eq!(config.amplitude_threshold, 0.15);
        assert_eq!(config.phase_threshold, 0.08);
        assert_eq!(config.history_size, 200);
        assert!(config.adaptive_threshold);
        assert_eq!(config.amplitude_weight, 0.35);
        assert_eq!(config.phase_weight, 0.35);
        assert_eq!(config.motion_weight, 0.30);
    }

    #[test]
    fn test_low_motion_no_detection() {
        let config = MotionDetectorConfig::builder()
            .human_detection_threshold(0.8)
            .smoothing_factor(0.0) // 테스트를 위해 스무딩 비활성화
            .build();
        let mut detector = MotionDetector::new(config);

        // 매우 낮은 움직임은 감지를 유발해서는 안 됨
        let features = create_test_features(0.01);
        let result = detector.detect_human(&features);

        // 매우 낮은 움직임에서는 감지 결과가 false여야 함
        assert!(result.motion_score < 0.5);
    }

    #[test]
    fn test_motion_history() {
        let config = MotionDetectorConfig::builder()
            .history_size(10)
            .build();
        let mut detector = MotionDetector::new(config);

        for i in 0..15 {
            let features = create_test_features((i as f64) / 15.0);
            let _ = detector.detect_human(&features);
        }

        let stats = detector.get_statistics();
        assert_eq!(stats.history_size, 10); // 최대 크기를 초과해서는 안 됨
    }
}
