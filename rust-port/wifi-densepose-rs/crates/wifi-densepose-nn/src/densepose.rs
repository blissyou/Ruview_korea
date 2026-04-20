//! 신체 부위 세분화 및 UV 좌표 회귀를 위한 DensePose 헤드 모듈.
//!
//! 이 모듈은 백본(backbone) 네트워크로부터 특징 맵(feature map)을 입력받아 
//! 각 픽셀에 대한 신체 부위 세분화 마스크와 UV 좌표 예측값을 생성하는 
//! DensePose 예측 헤드를 구현합니다.

use crate::error::{NnError, NnResult};
use crate::tensor::{Tensor, TensorShape, TensorStats};
use ndarray::Array4;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// DensePose 헤드 설정을 위한 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DensePoseConfig {
    /// 백본으로부터 전달받는 입력 채널 수
    pub input_channels: usize,
    /// 예측할 신체 부위 수 (배경 제외)
    pub num_body_parts: usize,
    /// UV 좌표 수 (일반적으로 U와 V를 위한 2)
    pub num_uv_coordinates: usize,
    /// 공유 컨볼루션(shared convolutions)을 위한 은닉 채널 크기 목록
    #[serde(default = "default_hidden_channels")]
    pub hidden_channels: Vec<usize>,
    /// 컨볼루션 커널 크기
    #[serde(default = "default_kernel_size")]
    pub kernel_size: usize,
    /// 컨볼루션 패딩(padding)
    #[serde(default = "default_padding")]
    pub padding: usize,
    /// 드롭아웃(Dropout) 비율
    #[serde(default = "default_dropout_rate")]
    pub dropout_rate: f32,
    /// 특징 피라미드 네트워크(FPN) 사용 여부
    #[serde(default)]
    pub use_fpn: bool,
    /// 사용할 FPN 레벨 목록
    #[serde(default = "default_fpn_levels")]
    pub fpn_levels: Vec<usize>,
    /// 출력 스트라이드(stride)
    #[serde(default = "default_output_stride")]
    pub output_stride: usize,
}

fn default_hidden_channels() -> Vec<usize> {
    vec![128, 64]
}

fn default_kernel_size() -> usize {
    3
}

fn default_padding() -> usize {
    1
}

fn default_dropout_rate() -> f32 {
    0.1
}

fn default_fpn_levels() -> Vec<usize> {
    vec![2, 3, 4, 5]
}

fn default_output_stride() -> usize {
    4
}

impl Default for DensePoseConfig {
    fn default() -> Self {
        Self {
            input_channels: 256,
            num_body_parts: 24,
            num_uv_coordinates: 2,
            hidden_channels: default_hidden_channels(),
            kernel_size: default_kernel_size(),
            padding: default_padding(),
            dropout_rate: default_dropout_rate(),
            use_fpn: false,
            fpn_levels: default_fpn_levels(),
            output_stride: default_output_stride(),
        }
    }
}

impl DensePoseConfig {
    /// 필수 파라미터를 사용하여 새로운 설정 생성
    pub fn new(input_channels: usize, num_body_parts: usize, num_uv_coordinates: usize) -> Self {
        Self {
            input_channels,
            num_body_parts,
            num_uv_coordinates,
            ..Default::default()
        }
    }

    /// 설정 유효성 검사
    pub fn validate(&self) -> NnResult<()> {
        if self.input_channels == 0 {
            return Err(NnError::config("input_channels는 양수여야 합니다"));
        }
        if self.num_body_parts == 0 {
            return Err(NnError::config("num_body_parts는 양수여야 합니다"));
        }
        if self.num_uv_coordinates == 0 {
            return Err(NnError::config("num_uv_coordinates는 양수여야 합니다"));
        }
        if self.hidden_channels.is_empty() {
            return Err(NnError::config("hidden_channels는 비어있을 수 없습니다"));
        }
        Ok(())
    }

    /// 배경 클래스를 포함한 세분화 출력 채널 수 가져오기
    pub fn segmentation_channels(&self) -> usize {
        self.num_body_parts + 1 // +1은 배경(background) 클래스용
    }
}

/// DensePose 헤드로부터의 출력 결과 구조체
#[derive(Debug, Clone)]
pub struct DensePoseOutput {
    /// 신체 부위 세분화 로짓(logits): (batch, num_parts+1, height, width)
    pub segmentation: Tensor,
    /// UV 좌표 예측값: (batch, 2, height, width)
    pub uv_coordinates: Tensor,
    /// 선택적 신뢰도 점수
    pub confidence: Option<ConfidenceScores>,
}

/// 예측 결과에 대한 신뢰도 점수 구조체
#[derive(Debug, Clone)]
pub struct ConfidenceScores {
    /// 픽셀당 세분화 신뢰도
    pub segmentation_confidence: Tensor,
    /// 픽셀당 UV 신뢰도
    pub uv_confidence: Tensor,
}

/// 신체 부위 세분화 및 UV 회귀를 위한 DensePose 헤드
///
/// 다양한 형식(ONNX, SafeTensors 등)으로 저장된 사전 학습된 
/// 가중치와 함께 작동하는 순수 추론 구현체입니다.
#[derive(Debug)]
pub struct DensePoseHead {
    config: DensePoseConfig,
    /// 네이티브 추론을 위해 캐싱된 가중치 (선택 사항)
    weights: Option<DensePoseWeights>,
}

/// 네이티브 Rust 추론을 위한 사전 학습된 가중치 구조체
#[derive(Debug, Clone)]
pub struct DensePoseWeights {
    /// 공유 컨볼루션 가중치: 각 레이어별 (weight, bias) 벡터
    pub shared_conv: Vec<ConvLayerWeights>,
    /// 세분화 헤드 가중치
    pub segmentation_head: Vec<ConvLayerWeights>,
    /// UV 회귀 헤드 가중치
    pub uv_head: Vec<ConvLayerWeights>,
}

/// 단일 컨볼루션 레이어의 가중치
#[derive(Debug, Clone)]
pub struct ConvLayerWeights {
    /// 컨볼루션 가중치: (out_channels, in_channels, kernel_h, kernel_w)
    pub weight: Array4<f32>,
    /// 편향(Bias): (out_channels,)
    pub bias: Option<ndarray::Array1<f32>>,
    /// 배치 정규화(Batch norm) 감마
    pub bn_gamma: Option<ndarray::Array1<f32>>,
    /// 배치 정규화 베타
    pub bn_beta: Option<ndarray::Array1<f32>>,
    /// 배치 정규화 실행 평균 (running mean)
    pub bn_mean: Option<ndarray::Array1<f32>>,
    /// 배치 정규화 실행 분산 (running var)
    pub bn_var: Option<ndarray::Array1<f32>>,
}

impl DensePoseHead {
    /// 설정을 사용하여 새로운 DensePose 헤드 생성
    pub fn new(config: DensePoseConfig) -> NnResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            weights: None,
        })
    }

    /// 네이티브 추론을 위해 미리 로드된 가중치와 함께 생성
    pub fn with_weights(config: DensePoseConfig, weights: DensePoseWeights) -> NnResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            weights: Some(weights),
        })
    }

    /// 설정 정보 반환
    pub fn config(&self) -> &DensePoseConfig {
        &self.config
    }

    /// 네이티브 추론을 위한 가중치가 로드되었는지 확인
    pub fn has_weights(&self) -> bool {
        self.weights.is_some()
    }

    /// 주어진 배치 크기에 대해 예상되는 입력 형태(shape) 가져오기
    pub fn expected_input_shape(&self, batch_size: usize, height: usize, width: usize) -> TensorShape {
        TensorShape::new(vec![batch_size, self.config.input_channels, height, width])
    }

    /// 입력 텐서 형태 유효성 검사
    pub fn validate_input(&self, input: &Tensor) -> NnResult<()> {
        let shape = input.shape();
        if shape.ndim() != 4 {
            return Err(NnError::shape_mismatch(
                vec![0, self.config.input_channels, 0, 0],
                shape.dims().to_vec(),
            ));
        }
        if shape.dim(1) != Some(self.config.input_channels) {
            return Err(NnError::invalid_input(format!(
                "{}개의 입력 채널이 예상되나, {:?}개를 받았습니다",
                self.config.input_channels,
                shape.dim(1)
            )));
        }
        Ok(())
    }

    /// DensePose 헤드를 통한 순전파(forward pass) 실행 (네이티브 Rust 구현)
    ///
    /// 로드된 가중치를 사용하여 추론을 수행합니다. ONNX 기반 추론의 경우 
    /// ONNX 백엔드를 직접 사용하십시오.
    ///
    /// # 에러
    /// 모델 가중치가 로드되지 않은 경우 에러를 반환합니다. forward()를 호출하기 전 
    /// `with_weights()`를 통해 가중치를 로드해야 합니다. 테스트 시에는 `forward_mock()`을 사용하십시오.
    pub fn forward(&self, input: &Tensor) -> NnResult<DensePoseOutput> {
        self.validate_input(input)?;

        if let Some(ref _weights) = self.weights {
            self.forward_native(input)
        } else {
            Err(NnError::inference("모델 가중치가 로드되지 않았습니다. forward()를 호출하기 전 with_weights()로 가중치를 로드하거나, 테스트를 위해 MockBackend를 사용하십시오."))
        }
    }

    /// 로드된 가중치를 사용한 네이티브 순전파
    fn forward_native(&self, input: &Tensor) -> NnResult<DensePoseOutput> {
        let weights = self.weights.as_ref().ok_or_else(|| {
            NnError::inference("네이티브 추론을 위한 가중치가 로드되지 않았습니다")
        })?;

        let input_arr = input.as_array4()?;
        let (batch, _channels, height, width) = input_arr.dim();

        // 공유 컨볼루션 적용
        let mut current = input_arr.clone();
        for layer_weights in &weights.shared_conv {
            current = self.apply_conv_layer(&current, layer_weights)?;
            current = self.apply_relu(&current);
        }

        // 세분화(Segmentation) 브랜치
        let mut seg_features = current.clone();
        for layer_weights in &weights.segmentation_head {
            seg_features = self.apply_conv_layer(&seg_features, layer_weights)?;
        }

        // UV 회귀 브랜치
        let mut uv_features = current;
        for layer_weights in &weights.uv_head {
            uv_features = self.apply_conv_layer(&uv_features, layer_weights)?;
        }
        // UV를 [0, 1] 범위로 정규화하기 위해 시그모이드(sigmoid) 적용
        uv_features = self.apply_sigmoid(&uv_features);

        Ok(DensePoseOutput {
            segmentation: Tensor::Float4D(seg_features),
            uv_coordinates: Tensor::Float4D(uv_features),
            confidence: None,
        })
    }

    /// 테스트를 위한 목(Mock) 순전파
    #[cfg(test)]
    fn forward_mock(&self, input: &Tensor) -> NnResult<DensePoseOutput> {
        let shape = input.shape();
        let batch = shape.dim(0).unwrap_or(1);
        let height = shape.dim(2).unwrap_or(64);
        let width = shape.dim(3).unwrap_or(64);

        // 업샘플링(2배) 이후의 출력 차원
        let out_height = height * 2;
        let out_width = width * 2;

        // 목 세분화 출력 생성
        let seg_shape = [batch, self.config.segmentation_channels(), out_height, out_width];
        let segmentation = Tensor::zeros_4d(seg_shape);

        // 목 UV 출력 생성
        let uv_shape = [batch, self.config.num_uv_coordinates, out_height, out_width];
        let uv_coordinates = Tensor::zeros_4d(uv_shape);

        Ok(DensePoseOutput {
            segmentation,
            uv_coordinates,
            confidence: None,
        })
    }

    /// 컨볼루션 레이어 적용
    fn apply_conv_layer(&self, input: &Array4<f32>, weights: &ConvLayerWeights) -> NnResult<Array4<f32>> {
        let (batch, in_channels, in_height, in_width) = input.dim();
        let (out_channels, _, kernel_h, kernel_w) = weights.weight.dim();

        let pad_h = self.config.padding;
        let pad_w = self.config.padding;
        let out_height = in_height + 2 * pad_h - kernel_h + 1;
        let out_width = in_width + 2 * pad_w - kernel_w + 1;

        let mut output = Array4::zeros((batch, out_channels, out_height, out_width));

        // 단순 컨볼루션 구현 (최적화되지 않음)
        for b in 0..batch {
            for oc in 0..out_channels {
                for oh in 0..out_height {
                    for ow in 0..out_width {
                        let mut sum = 0.0f32;
                        for ic in 0..in_channels {
                            for kh in 0..kernel_h {
                                for kw in 0..kernel_w {
                                    let ih = oh + kh;
                                    let iw = ow + kw;
                                    if ih >= pad_h && ih < in_height + pad_h
                                        && iw >= pad_w && iw < in_width + pad_w
                                    {
                                        let input_val = input[[b, ic, ih - pad_h, iw - pad_w]];
                                        sum += input_val * weights.weight[[oc, ic, kh, kw]];
                                    }
                                }
                            }
                        }
                        if let Some(ref bias) = weights.bias {
                            sum += bias[oc];
                        }
                        output[[b, oc, oh, ow]] = sum;
                    }
                }
            }
        }

        // 가중치가 존재하는 경우 배치 정규화(batch normalization) 적용
        if let (Some(gamma), Some(beta), Some(mean), Some(var)) = (
            &weights.bn_gamma,
            &weights.bn_beta,
            &weights.bn_mean,
            &weights.bn_var,
        ) {
            let eps = 1e-5;
            for b in 0..batch {
                for c in 0..out_channels {
                    let scale = gamma[c] / (var[c] + eps).sqrt();
                    let shift = beta[c] - mean[c] * scale;
                    for h in 0..out_height {
                        for w in 0..out_width {
                            output[[b, c, h, w]] = output[[b, c, h, w]] * scale + shift;
                        }
                    }
                }
            }
        }

        Ok(output)
    }

    /// ReLU 활성화 함수 적용
    fn apply_relu(&self, input: &Array4<f32>) -> Array4<f32> {
        input.mapv(|x| x.max(0.0))
    }

    /// 시그모이드 활성화 함수 적용
    fn apply_sigmoid(&self, input: &Array4<f32>) -> Array4<f32> {
        input.mapv(|x| 1.0 / (1.0 + (-x).exp()))
    }

    /// 예측 결과를 후처리하여 최종 출력물 획득
    pub fn post_process(&self, output: &DensePoseOutput) -> NnResult<PostProcessedOutput> {
        // 신체 부위 예측 (채널 축에 대해 argmax 수행)
        let body_parts = output.segmentation.argmax(1)?;

        // 신뢰도 점수 계산
        let seg_confidence = self.compute_segmentation_confidence(&output.segmentation)?;
        let uv_confidence = self.compute_uv_confidence(&output.uv_coordinates)?;

        Ok(PostProcessedOutput {
            body_parts,
            uv_coordinates: output.uv_coordinates.clone(),
            segmentation_confidence: seg_confidence,
            uv_confidence,
        })
    }

    /// 로짓(logits)으로부터 세분화 신뢰도 계산
    fn compute_segmentation_confidence(&self, logits: &Tensor) -> NnResult<Tensor> {
        // 소프트맥스(softmax) 적용 후 최대 확률값 추출
        let probs = logits.softmax(1)?;
        // 단순화를 위해 소프트맥스 출력값 반환
        // 완전한 구현에서는 채널 축을 따라 최대값을 계산하게 됨
        Ok(probs)
    }

    /// 예측값으로부터 UV 신뢰도 계산
    fn compute_uv_confidence(&self, uv: &Tensor) -> NnResult<Tensor> {
        // 예측 분산에 기반한 UV 신뢰도
        // 예측값이 더 일관적일수록 높은 신뢰도 부여
        let std = uv.std()?;
        let confidence_val = 1.0 / (1.0 + std);

        // 현재는 상수의 신뢰도를 가진 텐서 반환
        let shape = uv.shape();
        let arr = Array4::from_elem(
            (shape.dim(0).unwrap_or(1), 1, shape.dim(2).unwrap_or(1), shape.dim(3).unwrap_or(1)),
            confidence_val,
        );
        Ok(Tensor::Float4D(arr))
    }

    /// 디버깅을 위한 특징 통계 정보 가져오기
    pub fn get_output_stats(&self, output: &DensePoseOutput) -> NnResult<HashMap<String, TensorStats>> {
        let mut stats = HashMap::new();
        stats.insert("segmentation".to_string(), TensorStats::from_tensor(&output.segmentation)?);
        stats.insert("uv_coordinates".to_string(), TensorStats::from_tensor(&output.uv_coordinates)?);
        Ok(stats)
    }
}

/// 최종 예측 결과가 포함된 후처리된 출력물
#[derive(Debug, Clone)]
pub struct PostProcessedOutput {
    /// 픽셀당 신체 부위 레이블
    pub body_parts: Tensor,
    /// UV 좌표
    pub uv_coordinates: Tensor,
    /// 세분화 신뢰도
    pub segmentation_confidence: Tensor,
    /// UV 신뢰도
    pub uv_confidence: Tensor,
}

/// DensePose 사양에 따른 신체 부위 레이블
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BodyPart {
    /// 배경 (신체 없음)
    Background = 0,
    /// 몸통 (Torso)
    Torso = 1,
    /// 오른손
    RightHand = 2,
    /// 왼손
    LeftHand = 3,
    /// 왼발
    LeftFoot = 4,
    /// 오른발
    RightFoot = 5,
    /// 오른쪽 허벅지 (Upper leg right)
    UpperLegRight = 6,
    /// 왼쪽 허벅지 (Upper leg left)
    UpperLegLeft = 7,
    /// 오른쪽 종아리 (Lower leg right)
    LowerLegRight = 8,
    /// 왼쪽 종아리 (Lower leg left)
    LowerLegLeft = 9,
    /// 왼쪽 상완 (Upper arm left)
    UpperArmLeft = 10,
    /// 오른쪽 상완 (Upper arm right)
    UpperArmRight = 11,
    /// 왼쪽 하완 (Lower arm left)
    LowerArmLeft = 12,
    /// 오른쪽 하완 (Lower arm right)
    LowerArmRight = 13,
    /// 머리
    Head = 14,
}

impl BodyPart {
    /// 인덱스로부터 신체 부위 획득
    pub fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(BodyPart::Background),
            1 => Some(BodyPart::Torso),
            2 => Some(BodyPart::RightHand),
            3 => Some(BodyPart::LeftHand),
            4 => Some(BodyPart::LeftFoot),
            5 => Some(BodyPart::RightFoot),
            6 => Some(BodyPart::UpperLegRight),
            7 => Some(BodyPart::UpperLegLeft),
            8 => Some(BodyPart::LowerLegRight),
            9 => Some(BodyPart::LowerLegLeft),
            10 => Some(BodyPart::UpperArmLeft),
            11 => Some(BodyPart::UpperArmRight),
            12 => Some(BodyPart::LowerArmLeft),
            13 => Some(BodyPart::LowerArmRight),
            14 => Some(BodyPart::Head),
            _ => None,
        }
    }

    /// 표시용 이름 반환
    pub fn name(&self) -> &'static str {
        match self {
            BodyPart::Background => "Background",
            BodyPart::Torso => "Torso",
            BodyPart::RightHand => "Right Hand",
            BodyPart::LeftHand => "Left Hand",
            BodyPart::LeftFoot => "Left Foot",
            BodyPart::RightFoot => "Right Foot",
            BodyPart::UpperLegRight => "Upper Leg Right",
            BodyPart::UpperLegLeft => "Upper Leg Left",
            BodyPart::LowerLegRight => "Lower Leg Right",
            BodyPart::LowerLegLeft => "Lower Leg Left",
            BodyPart::UpperArmLeft => "Upper Arm Left",
            BodyPart::UpperArmRight => "Upper Arm Right",
            BodyPart::LowerArmLeft => "Lower Arm Left",
            BodyPart::LowerArmRight => "Lower Arm Right",
            BodyPart::Head => "Head",
        }
    }
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_config_validation() {
        let config = DensePoseConfig::default();
        assert!(config.validate().is_ok());

        let invalid_config = DensePoseConfig {
            input_channels: 0,
            ..Default::default()
        };
        assert!(invalid_config.validate().is_err());
    }

    #[test]
    fn test_densepose_head_creation() {
        let config = DensePoseConfig::new(256, 24, 2);
        let head = DensePoseHead::new(config).unwrap();
        assert!(!head.has_weights());
    }

    #[test]
    fn test_forward_without_weights_errors() {
        let config = DensePoseConfig::new(256, 24, 2);
        let head = DensePoseHead::new(config).unwrap();

        let input = Tensor::zeros_4d([1, 256, 64, 64]);
        let result = head.forward(&input);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("모델 가중치가 로드되지 않았습니다"));
    }

    #[test]
    fn test_mock_forward_pass() {
        let config = DensePoseConfig::new(256, 24, 2);
        let head = DensePoseHead::new(config).unwrap();

        let input = Tensor::zeros_4d([1, 256, 64, 64]);
        let output = head.forward_mock(&input).unwrap();

        // 출력 형태 확인
        assert_eq!(output.segmentation.shape().dim(1), Some(25)); // 24 + 1 배경
        assert_eq!(output.uv_coordinates.shape().dim(1), Some(2));
    }

    #[test]
    fn test_body_part_enum() {
        assert_eq!(BodyPart::from_index(0), Some(BodyPart::Background));
        assert_eq!(BodyPart::from_index(14), Some(BodyPart::Head));
        assert_eq!(BodyPart::from_index(100), None);

        assert_eq!(BodyPart::Torso.name(), "Torso");
    }
}
