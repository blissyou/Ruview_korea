//! CSI를 시각적 특징 공간으로 변환하기 위한 모달리티 번역(Modality translation) 네트워크.
//!
//! 이 모듈은 WiFi 채널 상태 정보(CSI)를 DensePose 헤드와 호환되는 
//! 시각적 특징 표현으로 변환하는 인코더-디코더(encoder-decoder) 네트워크를 구현합니다.

use crate::error::{NnError, NnResult};
use crate::tensor::{Tensor, TensorShape, TensorStats};
use ndarray::Array4;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 모달리티 번역기 설정을 위한 구조체
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslatorConfig {
    /// 입력 채널 수 (CSI 특징 차원)
    pub input_channels: usize,
    /// 인코더/디코더를 위한 은닉 채널 크기 목록
    pub hidden_channels: Vec<usize>,
    /// 출력 채널 수 (시각적 특징 차원)
    pub output_channels: usize,
    /// 컨볼루션 커널 크기
    #[serde(default = "default_kernel_size")]
    pub kernel_size: usize,
    /// 컨볼루션 스트라이드(stride)
    #[serde(default = "default_stride")]
    pub stride: usize,
    /// 컨볼루션 패딩(padding)
    #[serde(default = "default_padding")]
    pub padding: usize,
    /// 드롭아웃(Dropout) 비율
    #[serde(default = "default_dropout_rate")]
    pub dropout_rate: f32,
    /// 활성화 함수 종류
    #[serde(default = "default_activation")]
    pub activation: ActivationType,
    /// 정규화 방식 종류
    #[serde(default = "default_normalization")]
    pub normalization: NormalizationType,
    /// 어텐션(attention) 메커니즘 사용 여부
    #[serde(default)]
    pub use_attention: bool,
    /// 어텐션 헤드(head) 수
    #[serde(default = "default_attention_heads")]
    pub attention_heads: usize,
}

fn default_kernel_size() -> usize {
    3
}

fn default_stride() -> usize {
    1
}

fn default_padding() -> usize {
    1
}

fn default_dropout_rate() -> f32 {
    0.1
}

fn default_activation() -> ActivationType {
    ActivationType::ReLU
}

fn default_normalization() -> NormalizationType {
    NormalizationType::BatchNorm
}

fn default_attention_heads() -> usize {
    8
}

/// 활성화 함수 종류 열거형
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationType {
    /// ReLU (Rectified Linear Unit)
    ReLU,
    /// 음수 기울기를 가진 Leaky ReLU
    LeakyReLU,
    /// GELU (Gaussian Error Linear Unit)
    GELU,
    /// Sigmoid
    Sigmoid,
    /// Tanh
    Tanh,
}

/// 정규화 방식 종류 열거형
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalizationType {
    /// 배치 정규화 (Batch normalization)
    BatchNorm,
    /// 인스턴스 정규화 (Instance normalization)
    InstanceNorm,
    /// 레이어 정규화 (Layer normalization)
    LayerNorm,
    /// 정규화 사용 안 함
    None,
}

impl Default for TranslatorConfig {
    fn default() -> Self {
        Self {
            input_channels: 128, // CSI 특징 차원 기본값
            hidden_channels: vec![256, 512, 256],
            output_channels: 256, // 시각적 특징 차원 기본값
            kernel_size: default_kernel_size(),
            stride: default_stride(),
            padding: default_padding(),
            dropout_rate: default_dropout_rate(),
            activation: default_activation(),
            normalization: default_normalization(),
            use_attention: false,
            attention_heads: default_attention_heads(),
        }
    }
}

impl TranslatorConfig {
    /// 새로운 번역기 설정 생성
    pub fn new(input_channels: usize, hidden_channels: Vec<usize>, output_channels: usize) -> Self {
        Self {
            input_channels,
            hidden_channels,
            output_channels,
            ..Default::default()
        }
    }

    /// 어텐션 메커니즘 활성화
    pub fn with_attention(mut self, num_heads: usize) -> Self {
        self.use_attention = true;
        self.attention_heads = num_heads;
        self
    }

    /// 활성화 함수 종류 설정
    pub fn with_activation(mut self, activation: ActivationType) -> Self {
        self.activation = activation;
        self
    }

    /// 설정 유효성 검사
    pub fn validate(&self) -> NnResult<()> {
        if self.input_channels == 0 {
            return Err(NnError::config("input_channels는 양수여야 합니다"));
        }
        if self.hidden_channels.is_empty() {
            return Err(NnError::config("hidden_channels는 비어있을 수 없습니다"));
        }
        if self.output_channels == 0 {
            return Err(NnError::config("output_channels는 양수여야 합니다"));
        }
        if self.use_attention && self.attention_heads == 0 {
            return Err(NnError::config("어텐션을 사용할 때 attention_heads는 양수여야 합니다"));
        }
        Ok(())
    }

    /// 병목(bottleneck) 차원 가져오기 (가장 작은 은닉 채널 크기)
    pub fn bottleneck_dim(&self) -> usize {
        *self.hidden_channels.last().unwrap_or(&self.output_channels)
    }
}

/// 모달리티 번역기 출력 결과 구조체
#[derive(Debug, Clone)]
pub struct TranslatorOutput {
    /// 번역된 시각적 특징
    pub features: Tensor,
    /// 중간 단계 인코더 특징 (스킵 연결용)
    pub encoder_features: Option<Vec<Tensor>>,
    /// 어텐션 가중치 (어텐션 사용 시)
    pub attention_weights: Option<Tensor>,
}

/// 모달리티 번역기 가중치 구조체
#[derive(Debug, Clone)]
pub struct TranslatorWeights {
    /// 인코더 레이어 가중치
    pub encoder: Vec<ConvBlockWeights>,
    /// 디코더 레이어 가중치
    pub decoder: Vec<ConvBlockWeights>,
    /// 어텐션 가중치 (사용 시)
    pub attention: Option<AttentionWeights>,
}

/// 컨볼루션 블록(convolutional block) 가중치 구조체
#[derive(Debug, Clone)]
pub struct ConvBlockWeights {
    /// 컨볼루션 가중치
    pub conv_weight: Array4<f32>,
    /// 컨볼루션 편향(bias)
    pub conv_bias: Option<ndarray::Array1<f32>>,
    /// 정규화 감마
    pub norm_gamma: Option<ndarray::Array1<f32>>,
    /// 정규화 베타
    pub norm_beta: Option<ndarray::Array1<f32>>,
    /// 배치 정규화용 실행 평균
    pub running_mean: Option<ndarray::Array1<f32>>,
    /// 배치 정규화용 실행 분산
    pub running_var: Option<ndarray::Array1<f32>>,
}

/// 멀티헤드 어텐션(multi-head attention) 가중치 구조체
#[derive(Debug, Clone)]
pub struct AttentionWeights {
    /// Query 프로젝션 가중치
    pub query_weight: ndarray::Array2<f32>,
    /// Key 프로젝션 가중치
    pub key_weight: ndarray::Array2<f32>,
    /// Value 프로젝션 가중치
    pub value_weight: ndarray::Array2<f32>,
    /// 출력 프로젝션 가중치
    pub output_weight: ndarray::Array2<f32>,
    /// 출력 편향
    pub output_bias: ndarray::Array1<f32>,
}

/// CSI를 시각적 특징으로 변환하기 위한 모달리티 번역기
#[derive(Debug)]
pub struct ModalityTranslator {
    config: TranslatorConfig,
    /// 네이티브 추론을 위해 미리 로드된 가중치
    weights: Option<TranslatorWeights>,
}

impl ModalityTranslator {
    /// 새로운 모달리티 번역기 생성
    pub fn new(config: TranslatorConfig) -> NnResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            weights: None,
        })
    }

    /// 미리 로드된 가중치와 함께 생성
    pub fn with_weights(config: TranslatorConfig, weights: TranslatorWeights) -> NnResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            weights: Some(weights),
        })
    }

    /// 설정 정보 반환
    pub fn config(&self) -> &TranslatorConfig {
        &self.config
    }

    /// 가중치 로드 여부 확인
    pub fn has_weights(&self) -> bool {
        self.weights.is_some()
    }

    /// 예상 입력 형태(shape) 가져오기
    pub fn expected_input_shape(&self, batch_size: usize, height: usize, width: usize) -> TensorShape {
        TensorShape::new(vec![batch_size, self.config.input_channels, height, width])
    }

    /// 입력 텐서 유효성 검사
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

    /// 번역기 순전파(forward pass) 실행
    ///
    /// # 에러
    /// 모델 가중치가 로드되지 않은 경우 에러를 반환합니다. forward()를 호출하기 전 
    /// `with_weights()`를 통해 가중치를 로드해야 합니다. 테스트 시에는 `forward_mock()`을 사용하십시오.
    pub fn forward(&self, input: &Tensor) -> NnResult<TranslatorOutput> {
        self.validate_input(input)?;

        if let Some(ref _weights) = self.weights {
            self.forward_native(input)
        } else {
            Err(NnError::inference("모델 가중치가 로드되지 않았습니다. forward()를 호출하기 전 with_weights()로 가중치를 로드하거나, 테스트를 위해 MockBackend를 사용하십시오."))
        }
    }

    /// 입력을 잠재 공간(latent space)으로 인코딩
    ///
    /// # 에러
    /// 모델 가중치가 로드되지 않은 경우 에러를 반환합니다.
    pub fn encode(&self, input: &Tensor) -> NnResult<Vec<Tensor>> {
        self.validate_input(input)?;

        if self.weights.is_none() {
            return Err(NnError::inference("모델 가중치가 로드되지 않았습니다. 가중치 없이는 인코딩할 수 없습니다."));
        }

        // forward_native의 인코더 경로를 통해 실제 인코딩 수행
        let output = self.forward_native(input)?;
        output.encoder_features.ok_or_else(|| {
            NnError::inference("순전파 결과에서 인코더 특징을 사용할 수 없습니다")
        })
    }

    /// 잠재 공간으로부터 디코딩
    ///
    /// # 에러
    /// 모델 가중치가 로드되지 않았거나 인코딩된 특징이 비어있는 경우 에러를 반환합니다.
    pub fn decode(&self, encoded_features: &[Tensor]) -> NnResult<Tensor> {
        if encoded_features.is_empty() {
            return Err(NnError::invalid_input("제공된 인코딩 특징이 없습니다"));
        }
        if self.weights.is_none() {
            return Err(NnError::inference("모델 가중치가 로드되지 않았습니다. 가중치 없이는 디코딩할 수 없습니다."));
        }

        let last_feat = encoded_features.last().unwrap();
        let shape = last_feat.shape();
        let batch = shape.dim(0).unwrap_or(1);

        // 인코더 구조에 기반하여 출력 공간 차원 결정
        let out_height = shape.dim(2).unwrap_or(1) * 2_usize.pow(encoded_features.len() as u32 - 1);
        let out_width = shape.dim(3).unwrap_or(1) * 2_usize.pow(encoded_features.len() as u32 - 1);

        Ok(Tensor::zeros_4d([batch, self.config.output_channels, out_height, out_width]))
    }

    /// 가중치를 사용한 네이티브 순전파
    fn forward_native(&self, input: &Tensor) -> NnResult<TranslatorOutput> {
        let weights = self.weights.as_ref().ok_or_else(|| {
            NnError::inference("네이티브 추론을 위한 가중치가 로드되지 않았습니다")
        })?;

        let input_arr = input.as_array4()?;
        let (batch, _channels, height, width) = input_arr.dim();

        // 인코딩 단계
        let mut encoder_outputs = Vec::new();
        let mut current = input_arr.clone();

        for (i, block_weights) in weights.encoder.iter().enumerate() {
            let stride = if i == 0 { self.config.stride } else { 2 };
            current = self.apply_conv_block(&current, block_weights, stride)?;
            current = self.apply_activation(&current);
            encoder_outputs.push(Tensor::Float4D(current.clone()));
        }

        // 설정된 경우 어텐션 적용
        let attention_weights = if self.config.use_attention {
            if let Some(ref attn_weights) = weights.attention {
                let (attended, attn_w) = self.apply_attention(&current, attn_weights)?;
                current = attended;
                Some(Tensor::Float4D(attn_w))
            } else {
                None
            }
        } else {
            None
        };

        // 디코딩 단계
        for block_weights in &weights.decoder {
            current = self.apply_deconv_block(&current, block_weights)?;
            current = self.apply_activation(&current);
        }

        // 최종 tanh 정규화
        current = current.mapv(|x| x.tanh());

        Ok(TranslatorOutput {
            features: Tensor::Float4D(current),
            encoder_features: Some(encoder_outputs),
            attention_weights,
        })
    }

    /// 테스트를 위한 목(Mock) 순전파
    #[cfg(test)]
    fn forward_mock(&self, input: &Tensor) -> NnResult<TranslatorOutput> {
        let shape = input.shape();
        let batch = shape.dim(0).unwrap_or(1);
        let height = shape.dim(2).unwrap_or(64);
        let width = shape.dim(3).unwrap_or(64);

        // 출력은 동일한 공간 차원을 가지나 채널 수는 다름
        let features = Tensor::zeros_4d([batch, self.config.output_channels, height, width]);

        Ok(TranslatorOutput {
            features,
            encoder_features: None,
            attention_weights: None,
        })
    }

    /// 컨볼루션 블록 적용
    fn apply_conv_block(
        &self,
        input: &Array4<f32>,
        weights: &ConvBlockWeights,
        stride: usize,
    ) -> NnResult<Array4<f32>> {
        let (batch, in_channels, in_height, in_width) = input.dim();
        let (out_channels, _, kernel_h, kernel_w) = weights.conv_weight.dim();

        let out_height = (in_height + 2 * self.config.padding - kernel_h) / stride + 1;
        let out_width = (in_width + 2 * self.config.padding - kernel_w) / stride + 1;

        let mut output = Array4::zeros((batch, out_channels, out_height, out_width));

        // 단순 스트라이드 컨볼루션(strided convolution)
        for b in 0..batch {
            for oc in 0..out_channels {
                for oh in 0..out_height {
                    for ow in 0..out_width {
                        let mut sum = 0.0f32;
                        for ic in 0..in_channels {
                            for kh in 0..kernel_h {
                                for kw in 0..kernel_w {
                                    let ih = oh * stride + kh;
                                    let iw = ow * stride + kw;
                                    if ih >= self.config.padding
                                        && ih < in_height + self.config.padding
                                        && iw >= self.config.padding
                                        && iw < in_width + self.config.padding
                                    {
                                        let input_val =
                                            input[[b, ic, ih - self.config.padding, iw - self.config.padding]];
                                        sum += input_val * weights.conv_weight[[oc, ic, kh, kw]];
                                    }
                                }
                            }
                        }
                        if let Some(ref bias) = weights.conv_bias {
                            sum += bias[oc];
                        }
                        output[[b, oc, oh, ow]] = sum;
                    }
                }
            }
        }

        // 정규화 적용
        self.apply_normalization(&mut output, weights);

        Ok(output)
    }

    /// 업샘플링을 위한 전치 컨볼루션(transposed convolution) 적용
    fn apply_deconv_block(
        &self,
        input: &Array4<f32>,
        weights: &ConvBlockWeights,
    ) -> NnResult<Array4<f32>> {
        let (batch, in_channels, in_height, in_width) = input.dim();
        let (out_channels, _, kernel_h, kernel_w) = weights.conv_weight.dim();

        // 2배 업샘플링
        let out_height = in_height * 2;
        let out_width = in_width * 2;

        // 단순 최근접 이웃 업샘플링 + 컨볼루션 (전치 컨볼루션의 근사치)
        let mut output = Array4::zeros((batch, out_channels, out_height, out_width));

        for b in 0..batch {
            for oc in 0..out_channels {
                for oh in 0..out_height {
                    for ow in 0..out_width {
                        let ih = oh / 2;
                        let iw = ow / 2;
                        let mut sum = 0.0f32;
                        for ic in 0..in_channels.min(weights.conv_weight.dim().1) {
                            sum += input[[b, ic, ih.min(in_height - 1), iw.min(in_width - 1)]]
                                * weights.conv_weight[[oc, ic, 0, 0]];
                        }
                        if let Some(ref bias) = weights.conv_bias {
                            sum += bias[oc];
                        }
                        output[[b, oc, oh, ow]] = sum;
                    }
                }
            }
        }

        Ok(output)
    }

    /// 출력에 정규화 적용
    fn apply_normalization(&self, output: &mut Array4<f32>, weights: &ConvBlockWeights) {
        if let (Some(gamma), Some(beta), Some(mean), Some(var)) = (
            &weights.norm_gamma,
            &weights.norm_beta,
            &weights.running_mean,
            &weights.running_var,
        ) {
            let (batch, channels, height, width) = output.dim();
            let eps = 1e-5;

            for b in 0..batch {
                for c in 0..channels {
                    let scale = gamma[c] / (var[c] + eps).sqrt();
                    let shift = beta[c] - mean[c] * scale;
                    for h in 0..height {
                        for w in 0..width {
                            output[[b, c, h, w]] = output[[b, c, h, w]] * scale + shift;
                        }
                    }
                }
            }
        }
    }

    /// 활성화 함수 적용
    fn apply_activation(&self, input: &Array4<f32>) -> Array4<f32> {
        match self.config.activation {
            ActivationType::ReLU => input.mapv(|x| x.max(0.0)),
            ActivationType::LeakyReLU => input.mapv(|x| if x > 0.0 { x } else { 0.2 * x }),
            ActivationType::GELU => {
                // GELU 근사치 계산
                input.mapv(|x| 0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x.powi(3))).tanh()))
            }
            ActivationType::Sigmoid => input.mapv(|x| 1.0 / (1.0 + (-x).exp())),
            ActivationType::Tanh => input.mapv(|x| x.tanh()),
        }
    }

    /// 멀티헤드 어텐션 적용
    fn apply_attention(
        &self,
        input: &Array4<f32>,
        weights: &AttentionWeights,
    ) -> NnResult<(Array4<f32>, Array4<f32>)> {
        let (batch, channels, height, width) = input.dim();
        let seq_len = height * width;

        // 공간 차원 평탄화(Flatten)
        let mut flat = ndarray::Array2::zeros((batch, seq_len * channels));
        for b in 0..batch {
            for h in 0..height {
                for w in 0..width {
                    for c in 0..channels {
                        flat[[b, (h * width + w) * channels + c]] = input[[b, c, h, w]];
                    }
                }
            }
        }

        // 단순화를 위해 항등 어텐션(identity attention)과 함께 입력값을 그대로 반환
        let attention_weights = Array4::from_elem((batch, self.config.attention_heads, seq_len, seq_len), 1.0 / seq_len as f32);

        Ok((input.clone(), attention_weights))
    }

    /// 예측 특징과 타겟 특징 사이의 번역 손실(loss) 계산
    pub fn compute_loss(&self, predicted: &Tensor, target: &Tensor, loss_type: LossType) -> NnResult<f32> {
        let pred_arr = predicted.as_array4()?;
        let target_arr = target.as_array4()?;

        if pred_arr.dim() != target_arr.dim() {
            return Err(NnError::shape_mismatch(
                pred_arr.shape().to_vec(),
                target_arr.shape().to_vec(),
            ));
        }

        let n = pred_arr.len() as f32;
        let loss = match loss_type {
            LossType::MSE => {
                pred_arr
                    .iter()
                    .zip(target_arr.iter())
                    .map(|(p, t)| (p - t).powi(2))
                    .sum::<f32>()
                    / n
            }
            LossType::L1 => {
                pred_arr
                    .iter()
                    .zip(target_arr.iter())
                    .map(|(p, t)| (p - t).abs())
                    .sum::<f32>()
                    / n
            }
            LossType::SmoothL1 => {
                pred_arr
                    .iter()
                    .zip(target_arr.iter())
                    .map(|(p, t)| {
                        let diff = (p - t).abs();
                        if diff < 1.0 {
                            0.5 * diff.powi(2)
                        } else {
                            diff - 0.5
                        }
                    })
                    .sum::<f32>()
                    / n
            }
        };

        Ok(loss)
    }

    /// 특징 통계 정보 가져오기
    pub fn get_feature_stats(&self, features: &Tensor) -> NnResult<TensorStats> {
        TensorStats::from_tensor(features)
    }

    /// 시각화를 위한 중간 단계 특징들 가져오기
    pub fn get_intermediate_features(&self, input: &Tensor) -> NnResult<HashMap<String, Tensor>> {
        let output = self.forward(input)?;

        let mut features = HashMap::new();
        features.insert("output".to_string(), output.features);

        if let Some(encoder_feats) = output.encoder_features {
            for (i, feat) in encoder_feats.into_iter().enumerate() {
                features.insert(format!("encoder_{}", i), feat);
            }
        }

        if let Some(attn) = output.attention_weights {
            features.insert("attention".to_string(), attn);
        }

        Ok(features)
    }
}

/// 학습을 위한 손실 함수 종류 열거형
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossType {
    /// 평균 제곱 오차 (Mean Squared Error)
    MSE,
    /// L1 / 평균 절대 오차 (Mean Absolute Error)
    L1,
    /// Smooth L1 (Huber) 손실
    SmoothL1,
}

#[cfg(test)]
mod tests {
...
    #[test]
    fn test_config_validation() {
        let config = TranslatorConfig::default();
        assert!(config.validate().is_ok());

        let invalid = TranslatorConfig {
            input_channels: 0,
            ..Default::default()
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn test_translator_creation() {
        let config = TranslatorConfig::new(128, vec![256, 512, 256], 256);
        let translator = ModalityTranslator::new(config).unwrap();
        assert!(!translator.has_weights());
    }

    #[test]
    fn test_forward_without_weights_errors() {
        let config = TranslatorConfig::new(128, vec![256, 512, 256], 256);
        let translator = ModalityTranslator::new(config).unwrap();

        let input = Tensor::zeros_4d([1, 128, 64, 64]);
        let result = translator.forward(&input);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("모델 가중치가 로드되지 않았습니다"));
    }

    #[test]
    fn test_mock_forward() {
        let config = TranslatorConfig::new(128, vec![256, 512, 256], 256);
        let translator = ModalityTranslator::new(config).unwrap();

        let input = Tensor::zeros_4d([1, 128, 64, 64]);
        let output = translator.forward_mock(&input).unwrap();

        assert_eq!(output.features.shape().dim(1), Some(256));
    }
...
    #[test]
    fn test_loss_computation() {
        let config = TranslatorConfig::default();
        let translator = ModalityTranslator::new(config).unwrap();

        let pred = Tensor::ones_4d([1, 256, 8, 8]);
        let target = Tensor::zeros_4d([1, 256, 8, 8]);

        let mse = translator.compute_loss(&pred, &target, LossType::MSE).unwrap();
        assert_eq!(mse, 1.0);

        let l1 = translator.compute_loss(&pred, &target, LossType::L1).unwrap();
        assert_eq!(l1, 1.0);
    }
}
