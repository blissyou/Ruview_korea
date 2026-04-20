#!/usr/bin/env node
/**
 * WiFlow 포즈 추정 학습 파이프라인
 *
 * 수집된 CSI 데이터를 바탕으로 WiFlow 아키텍처(arXiv:2602.08661)를 학습시킵니다.
 * ruvllm 학습 인프라를 확장하여 WiFlow 전용 단계를 추가했습니다:
 *
 *   단계 0: CSI 데이터 로드 + 진폭 추출 + 20프레임 윈도잉(windowing)
 *   단계 1: 대조 사전 학습(Contrastive pretraining, 시간적 일관성 손실 함수 사용)
 *   단계 2: 지도 포즈 학습 (SmoothL1 + 뼈대 제약 손실 함수 사용)
 *   단계 3: LoRA 기반의 방(room)별 최적화 적응
 *   단계 4: 양자화 (TurboQuant INT8 타겟: 약 2.5 MB)
 *   단계 5: 모델 내보내기 (SafeTensors + ONNX 호환 + RVF 형식)
 *
 * 사용법:
 *   node scripts/train-wiflow.js --data data/recordings/pretrain-*.csi.jsonl
 *   node scripts/train-wiflow.js --data data/recordings/*.csi.jsonl --epochs 50 --output models/wiflow-v1
 *   node scripts/train-wiflow.js --data data/recordings/*.csi.jsonl --contrastive-only
 *
 * ADR 문서: docs/adr/ADR-072-wiflow-architecture.md
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { parseArgs } = require('util');

// ---------------------------------------------------------------------------
// 의존성 경로 확인
// ---------------------------------------------------------------------------
const RUVLLM_PATH = path.resolve(__dirname, '..', 'vendor', 'ruvector', 'npm', 'packages', 'ruvllm', 'src');

const {
  ContrastiveTrainer,
  cosineSimilarity,
  tripletLoss,
  infoNCELoss,
  computeGradient,
} = require(path.join(RUVLLM_PATH, 'contrastive.js'));

const {
  TrainingPipeline,
} = require(path.join(RUVLLM_PATH, 'training.js'));

const {
  LoraAdapter,
  LoraManager,
} = require(path.join(RUVLLM_PATH, 'lora.js'));

const {
  EwcManager,
} = require(path.join(RUVLLM_PATH, 'sona.js'));

const {
  SafeTensorsWriter,
  ModelExporter,
} = require(path.join(RUVLLM_PATH, 'export.js'));

const {
  WiFlowModel,
  COCO_KEYPOINTS,
  BONE_CONNECTIONS,
  BONE_LENGTH_PRIORS,
  smoothL1,
  createRng,
  gaussianRng,
  estimateFLOPs,
} = require(path.join(__dirname, 'wiflow-model.js'));

// ---------------------------------------------------------------------------
// CLI 인자 파싱
// ---------------------------------------------------------------------------
const { values: args } = parseArgs({
  options: {
    data: { type: 'string', short: 'd' },
    output: { type: 'string', short: 'o', default: 'models/wiflow-v1' },
    epochs: { type: 'string', short: 'e', default: '30' },
    'batch-size': { type: 'string', default: '8' },
    'learning-rate': { type: 'string', default: '0.001' },
    'lora-rank': { type: 'string', default: '4' },
    'quantize-bits': { type: 'string', default: '8' },
    'contrastive-only': { type: 'boolean', default: false },
    'max-samples': { type: 'string', default: '0' },
    'time-steps': { type: 'string', default: '20' },
    'subcarriers': { type: 'string', default: '128' },
    seed: { type: 'string', default: '42' },
    verbose: { type: 'boolean', short: 'v', default: false },
  },
  strict: true,
});

if (!args.data) {
  console.error('사용법: node scripts/train-wiflow.js --data <CSI-JSONL-경로> [--output 출력디렉토리] [--epochs 에폭수]');
  process.exit(1);
}

const CONFIG = {
  dataGlob: args.data,
  outputDir: args.output,
  epochs: parseInt(args.epochs, 10),
  batchSize: parseInt(args['batch-size'], 10),
  learningRate: parseFloat(args['learning-rate']),
  loraRank: parseInt(args['lora-rank'], 10),
  quantizeBits: parseInt(args['quantize-bits'], 10),
  contrastiveOnly: args['contrastive-only'],
  maxSamples: parseInt(args['max-samples'], 10) || 0,
  timeSteps: parseInt(args['time-steps'], 10),
  subcarriers: parseInt(args['subcarriers'], 10),
  seed: parseInt(args.seed, 10),
  verbose: args.verbose,

  // 대조 학습(Contrastive) 하이퍼파라미터
  margin: 0.3,
  temperature: 0.07,
  contrastiveEpochs: 3,

  // 뼈대 제약 조건 가중치
  boneWeight: 0.2,
};

// ---------------------------------------------------------------------------
// 데이터 로딩 및 CSI 진폭 추출
// ---------------------------------------------------------------------------

/**
 * CSI JSONL 파일을 파싱하여 원시 CSI 프레임을 추출합니다.
 */
function loadCsiData(filePath) {
  const rawCsi = [];
  const features = [];
  const vitals = [];

  const content = fs.readFileSync(filePath, 'utf-8');
  for (const line of content.split('\n')) {
    if (!line.trim()) continue;
    try {
      const frame = JSON.parse(line);
      switch (frame.type) {
        case 'raw_csi':
          rawCsi.push({
            timestamp: frame.timestamp,
            nodeId: frame.node_id,
            subcarriers: frame.subcarriers,
            iqHex: frame.iq_hex,
            rssi: frame.rssi,
          });
          break;
        case 'feature':
          features.push({
            timestamp: frame.timestamp,
            nodeId: frame.node_id,
            features: frame.features,
            rssi: frame.rssi,
          });
          break;
        case 'vitals':
          vitals.push({
            timestamp: frame.timestamp,
            nodeId: frame.node_id,
            presenceScore: frame.presence_score,
            motionEnergy: frame.motion_energy,
            breathingBpm: frame.breathing_bpm,
            heartrateBpm: frame.heartrate_bpm,
            nPersons: frame.n_persons,
          });
          break;
      }
    } catch (_) { /* 잘못된 형식은 무시 */ }
  }

  return { rawCsi, features, vitals };
}

/**
 * IQ 16진수 문자열을 복소수 쌍 [I0, Q0, I1, Q1, ...]로 파싱합니다.
 * 각 I/Q 값은 부호 있는 바이트(signed byte)입니다.
 */
function parseIqHex(hexStr) {
  const bytes = [];
  for (let i = 0; i < hexStr.length; i += 2) {
    let val = parseInt(hexStr.substr(i, 2), 16);
    if (val > 127) val -= 256; // 부호 있는 바이트 처리
    bytes.push(val);
  }
  return bytes;
}

/**
 * 주어진 서브캐리어 수에 대해 IQ 데이터로부터 진폭을 추출합니다.
 * nSubcarriers 길이의 Float32Array 진폭 배열을 반환합니다.
 * WiFlow 논문의 권장 사항에 따라 첫 번째 I/Q 쌍(DC 오프셋)은 건너뜁니다.
 */
function extractAmplitude(iqBytes, nSubcarriers) {
  const amp = new Float32Array(nSubcarriers);
  // 각 서브캐리어는 2바이트(I, Q)를 가지며, 첫 번째 쌍은 종종 DC/패딩입니다.
  const start = 2; // 첫 번째 IQ 쌍(인덱스 0, 1) 건너뜀
  for (let sc = 0; sc < nSubcarriers; sc++) {
    const idx = start + sc * 2;
    if (idx + 1 < iqBytes.length) {
      const I = iqBytes[idx];
      const Q = iqBytes[idx + 1];
      amp[sc] = Math.sqrt(I * I + Q * Q);
    }
  }
  return amp;
}

/**
 * 시간 윈도우 내에서 서브캐리어별로 진폭을 정규화합니다(평균 0, 분산 1).
 */
function normalizeAmplitude(window) {
  // window: Float32Array [nSubcarriers]의 배열
  const T = window.length;
  if (T === 0) return [];
  const nSc = window[0].length;

  // 서브캐리어별 평균 및 표준편차 계산
  const mean = new Float32Array(nSc);
  const std = new Float32Array(nSc);
  for (let sc = 0; sc < nSc; sc++) {
    let sum = 0;
    for (let t = 0; t < T; t++) sum += window[t][sc];
    mean[sc] = sum / T;
    let varSum = 0;
    for (let t = 0; t < T; t++) varSum += (window[t][sc] - mean[sc]) ** 2;
    std[sc] = Math.sqrt(varSum / T) || 1;
  }

  return window.map(frame => {
    const normed = new Float32Array(nSc);
    for (let sc = 0; sc < nSc; sc++) {
      normed[sc] = (frame[sc] - mean[sc]) / std[sc];
    }
    return normed;
  });
}

/**
 * CSI 진폭 데이터의 슬라이딩 윈도우를 생성합니다.
 * { input: Float32Array[nSc * T], timestamp, nodeId } 객체 배열을 반환합니다.
 */
function createWindows(rawCsi, nSubcarriers, timeSteps) {
  // nodeId별로 그룹화하고 타임스탬프 순으로 정렬
  const byNode = {};
  for (const frame of rawCsi) {
    if (!byNode[frame.nodeId]) byNode[frame.nodeId] = [];
    byNode[frame.nodeId].push(frame);
  }

  const windows = [];

  for (const nodeId of Object.keys(byNode)) {
    const frames = byNode[nodeId].sort((a, b) => a.timestamp - b.timestamp);

    // 진폭 추출
    const amplitudes = frames.map(f => {
      const iq = parseIqHex(f.iqHex);
      return extractAmplitude(iq, nSubcarriers);
    });

    // 보폭(stride) 1로 슬라이딩 윈도우 생성
    for (let i = 0; i <= amplitudes.length - timeSteps; i++) {
      const windowFrames = amplitudes.slice(i, i + timeSteps);
      const normalized = normalizeAmplitude(windowFrames);

      // [nSubcarriers, timeSteps] 형태로 평탄화 (채널 우선 순서)
      const input = new Float32Array(nSubcarriers * timeSteps);
      for (let sc = 0; sc < nSubcarriers; sc++) {
        for (let t = 0; t < timeSteps; t++) {
          input[sc * timeSteps + t] = normalized[t][sc];
        }
      }

      windows.push({
        input,
        timestamp: frames[i + timeSteps - 1].timestamp,
        startTimestamp: frames[i].timestamp,
        nodeId: parseInt(nodeId),
      });
    }
  }

  return windows;
}

/**
 * 생체 지표 및 움직임 데이터로부터 포즈 프록시(proxy) 라벨을 생성합니다.
 * 이는 카메라가 없는 파이프라인으로, 실제 정답(Ground Truth) 키포인트는 없지만
 * 센서 데이터를 통해 대략적인 포즈 프록시를 생성할 수 있습니다.
 *
 * 전략:
 *   - 사람 감지됨 (presence > 0.3): 중앙에 서 있는 스켈레톤 배치
 *   - 움직임 큼 (energy > 2): 사지에 무작위 변동 추가
 *   - 다인원: 스켈레톤을 수평 방향으로 오프셋 이동
 *   - 존재 감지 안 됨: null 반환 (건너뜀)
 */
function generatePoseProxy(timestamp, nodeId, vitals, rng) {
  // 해당 타임스탬프 및 노드와 가장 가까운 생체 지표 데이터 찾기
  let nearest = null;
  let bestDist = Infinity;
  for (const v of vitals) {
    if (v.nodeId !== nodeId) continue;
    const dist = Math.abs(v.timestamp - timestamp);
    if (dist < bestDist) {
      bestDist = dist;
      nearest = v;
    }
  }

  if (!nearest || bestDist > 2.0 || nearest.presenceScore <= 0.1) {
    return null; // 사람 감지 안 됨
  }

  // 기본 서 있는 스켈레톤 (COCO 17 키포인트, [0,1] 정규화됨)
  const baseKeypoints = new Float32Array([
    0.50, 0.10,  // 0: nose
    0.48, 0.08,  // 1: left_eye
    0.52, 0.08,  // 2: right_eye
    0.45, 0.09,  // 3: left_ear
    0.55, 0.09,  // 4: right_ear
    0.40, 0.25,  // 5: left_shoulder
    0.60, 0.25,  // 6: right_shoulder
    0.35, 0.40,  // 7: left_elbow
    0.65, 0.40,  // 8: right_elbow
    0.32, 0.55,  // 9: left_wrist
    0.68, 0.55,  // 10: right_wrist
    0.43, 0.55,  // 11: left_hip
    0.57, 0.55,  // 12: right_hip
    0.42, 0.72,  // 13: left_knee
    0.58, 0.72,  // 14: right_knee
    0.41, 0.90,  // 15: left_ankle
    0.59, 0.90,  // 16: right_ankle
  ]);

  const keypoints = new Float32Array(baseKeypoints);
  const gauss = gaussianRng(rng);

  // 움직임 기반 변동 추가
  const motionScale = Math.min(nearest.motionEnergy / 10.0, 0.15);
  for (let i = 0; i < keypoints.length; i++) {
    keypoints[i] += gauss() * motionScale;
    // [0.01, 0.99] 범위로 클램핑
    keypoints[i] = Math.max(0.01, Math.min(0.99, keypoints[i]));
  }

  // 상체에 호흡 관련 미세 움직임 추가
  if (nearest.breathingBpm > 0) {
    const breathPhase = (nearest.timestamp * nearest.breathingBpm / 60.0) * 2 * Math.PI;
    const breathAmp = 0.005; // 매우 작음
    for (const idx of [5, 6, 11, 12]) { // 양 어깨 및 엉덩이
      keypoints[idx * 2 + 1] += Math.sin(breathPhase) * breathAmp;
    }
  }

  return {
    keypoints,
    confidence: nearest.presenceScore,
    isProxy: true,
  };
}

/**
 * glob 패턴을 파일 목록으로 해석합니다.
 */
function resolveGlob(pattern) {
  if (!pattern.includes('*')) {
    return fs.existsSync(pattern) ? [pattern] : [];
  }
  const dir = path.dirname(pattern);
  const base = path.basename(pattern);
  const regex = new RegExp('^' + base.replace(/\*/g, '.*') + '$');
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir)
    .filter(f => regex.test(f))
    .map(f => path.join(dir, f));
}

// ---------------------------------------------------------------------------
// 양자화 (train-ruvllm.js에서 가져옴)
// ---------------------------------------------------------------------------

function quantizeWeights(weights, bits) {
  const maxVal = 2 ** bits - 1;
  let wMin = Infinity, wMax = -Infinity;
  for (let i = 0; i < weights.length; i++) {
    if (weights[i] < wMin) wMin = weights[i];
    if (weights[i] > wMax) wMax = weights[i];
  }
  const range = wMax - wMin || 1e-10;
  const scale = range / maxVal;
  const zeroPoint = Math.round(-wMin / scale);

  const qValues = new Uint8Array(weights.length);
  for (let i = 0; i < weights.length; i++) {
    let q = Math.round((weights[i] - wMin) / scale);
    qValues[i] = Math.max(0, Math.min(maxVal, q));
  }

  let packed;
  if (bits === 8) {
    packed = new Uint8Array(weights.length);
    for (let i = 0; i < weights.length; i++) packed[i] = qValues[i];
  } else if (bits === 4) {
    packed = new Uint8Array(Math.ceil(weights.length / 2));
    for (let i = 0; i < weights.length; i += 2) {
      const hi = qValues[i] & 0x0F;
      const lo = (i + 1 < weights.length) ? (qValues[i + 1] & 0x0F) : 0;
      packed[i >> 1] = (hi << 4) | lo;
    }
  } else if (bits === 2) {
    packed = new Uint8Array(Math.ceil(weights.length / 4));
    for (let i = 0; i < weights.length; i += 4) {
      let byte = 0;
      for (let k = 0; k < 4; k++) {
        const val = (i + k < weights.length) ? (qValues[i + k] & 0x03) : 0;
        byte |= val << (6 - k * 2);
      }
      packed[Math.floor(i / 4)] = byte;
    }
  } else {
    packed = new Uint8Array(weights.length);
    for (let i = 0; i < weights.length; i++) packed[i] = qValues[i];
  }

  const originalSize = weights.length * 4;
  return {
    quantized: packed, scale, zeroPoint, bits,
    numWeights: weights.length, originalSize,
    quantizedSize: packed.length,
    compressionRatio: originalSize / packed.length,
  };
}

function dequantizeWeights(packed, scale, zeroPoint, bits, numWeights) {
  const result = new Float32Array(numWeights);
  if (bits === 8) {
    for (let i = 0; i < numWeights; i++) result[i] = (packed[i] - zeroPoint) * scale;
  } else if (bits === 4) {
    for (let i = 0; i < numWeights; i++) {
      const byteIdx = i >> 1;
      const nibble = (i % 2 === 0) ? (packed[byteIdx] >> 4) & 0x0F : packed[byteIdx] & 0x0F;
      result[i] = (nibble - zeroPoint) * scale;
    }
  } else if (bits === 2) {
    for (let i = 0; i < numWeights; i++) {
      const byteIdx = Math.floor(i / 4);
      const shift = 6 - (i % 4) * 2;
      const val = (packed[byteIdx] >> shift) & 0x03;
      result[i] = (val - zeroPoint) * scale;
    }
  }
  return result;
}

function quantizationQuality(original, dequantized) {
  let sumSqErr = 0;
  const n = Math.min(original.length, dequantized.length);
  for (let i = 0; i < n; i++) sumSqErr += (original[i] - dequantized[i]) ** 2;
  return Math.sqrt(sumSqErr / n);
}

// ---------------------------------------------------------------------------
// 결정론적 셔플 (Deterministic shuffle)
// ---------------------------------------------------------------------------

function shuffleArray(arr, seed) {
  const result = [...arr];
  let s = seed;
  for (let i = result.length - 1; i > 0; i--) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const j = (s >>> 0) % (i + 1);
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

// ---------------------------------------------------------------------------
// 메인 학습 파이프라인
// ---------------------------------------------------------------------------

async function main() {
  const startTime = Date.now();
  console.log('=== WiFlow 포즈 추정 학습 파이프라인 ===');
  console.log(`설정: epochs=${CONFIG.epochs} batch=${CONFIG.batchSize} lr=${CONFIG.learningRate}`);
  console.log(`        subcarriers=${CONFIG.subcarriers} timeSteps=${CONFIG.timeSteps} seed=${CONFIG.seed}`);
  console.log('');

  // -----------------------------------------------------------------------
  // 1단계: CSI 데이터 로드
  // -----------------------------------------------------------------------
  console.log('[1/7] CSI 데이터 로드 중...');
  const files = resolveGlob(CONFIG.dataGlob);
  if (files.length === 0) {
    console.error(`일치하는 파일을 찾을 수 없음: ${CONFIG.dataGlob}`);
    process.exit(1);
  }

  let allRawCsi = [];
  let allFeatures = [];
  let allVitals = [];

  for (const file of files) {
    console.log(`  로드 중: ${path.basename(file)}`);
    const { rawCsi, features, vitals } = loadCsiData(file);
    allRawCsi = allRawCsi.concat(rawCsi);
    allFeatures = allFeatures.concat(features);
    allVitals = allVitals.concat(vitals);
  }

  console.log(`  원시 CSI 프레임: ${allRawCsi.length}`);
  console.log(`  특징 벡터 프레임: ${allFeatures.length}`);
  console.log(`  생체 지표 프레임: ${allVitals.length}`);
  console.log(`  노드 목록: ${[...new Set(allRawCsi.map(f => f.nodeId))].join(', ')}`);

  if (allRawCsi.length === 0) {
    console.error('원시 CSI 프레임을 찾을 수 없습니다. WiFlow는 원시 IQ 데이터(type="raw_csi")가 필요합니다.');
    process.exit(1);
  }

  // 데이터 내의 서브캐리어 수 확인
  const scCounts = new Map();
  for (const f of allRawCsi) {
    scCounts.set(f.subcarriers, (scCounts.get(f.subcarriers) || 0) + 1);
  }
  console.log(`  서브캐리어 분포: ${[...scCounts.entries()].map(([k,v]) => `${k}sc: ${v} 프레임`).join(', ')}`);

  // 대상 서브캐리어 수 사용; 다른 수를 가진 프레임은 리샘플링됩니다.
  const targetSc = CONFIG.subcarriers;

  // -----------------------------------------------------------------------
  // 2단계: 진폭 윈도우 생성
  // -----------------------------------------------------------------------
  console.log('\n[2/7] 진폭 추출 및 윈도우 생성 중...');

  // 프레임의 서브캐리어 수가 타겟과 다르면 타겟 수에 맞춰 리샘플링
  const resampledCsi = allRawCsi.map(f => {
    if (f.subcarriers === targetSc) return f;
    // 서브캐리어 수가 부족하면(예: 64개) 128개로 제로 패딩, 많으면 절단
    const iq = parseIqHex(f.iqHex);
    const amp = extractAmplitude(iq, f.subcarriers);
    // 선형 보간을 통해 진폭을 targetSc로 리샘플링
    const resampled = new Float32Array(targetSc);
    for (let i = 0; i < targetSc; i++) {
      const srcIdx = (i / targetSc) * f.subcarriers;
      const lo = Math.floor(srcIdx);
      const hi = Math.min(lo + 1, f.subcarriers - 1);
      const frac = srcIdx - lo;
      resampled[i] = amp[lo] * (1 - frac) + amp[hi] * frac;
    }
    // 진폭만 있는 가짜 iqHex로 재인코딩 (Q=0)
    const newIq = [];
    newIq.push(0, 0); // DC 오프셋
    for (let i = 0; i < targetSc; i++) {
      const v = Math.round(Math.min(127, Math.max(-128, resampled[i])));
      newIq.push(v, 0); // I = 진폭, Q = 0
    }
    const hexStr = newIq.map(b => {
      const unsigned = b < 0 ? b + 256 : b;
      return unsigned.toString(16).padStart(2, '0');
    }).join('');
    return { ...f, iqHex: hexStr, subcarriers: targetSc };
  });

  const windows = createWindows(resampledCsi, targetSc, CONFIG.timeSteps);
  console.log(`  생성된 윈도우: ${windows.length} (원시 프레임 ${allRawCsi.length}개 기준)`);
  console.log(`  윈도우 형태: [${targetSc}, ${CONFIG.timeSteps}] = 총 ${targetSc * CONFIG.timeSteps}개 값`);

  if (windows.length === 0) {
    console.error(`${CONFIG.timeSteps}단계 윈도우를 생성하기 위한 연속 프레임이 부족합니다.`);
    process.exit(1);
  }

  // -----------------------------------------------------------------------
  // 3단계: WiFlow 모델 초기화
  // -----------------------------------------------------------------------
  console.log('\n[3/7] WiFlow 모델 초기화 중...');
  const model = new WiFlowModel({
    inputChannels: targetSc,
    timeSteps: CONFIG.timeSteps,
    numKeypoints: 17,
    numHeads: 8,
    seed: CONFIG.seed,
  });

  const breakdown = model.paramBreakdown();
  console.log(`  파라미터 수: ${model.numParams().toLocaleString()}`);
  console.log(`    TCN:              ${breakdown.tcn.toLocaleString()}`);
  console.log(`    공간 인코더:      ${breakdown.spatialEncoder.toLocaleString()}`);
  console.log(`    축성 어텐션:      ${breakdown.axialAttention.toLocaleString()}`);
  console.log(`    디코더:           ${breakdown.decoder.toLocaleString()}`);

  const flops = estimateFLOPs({ inputChannels: targetSc, timeSteps: CONFIG.timeSteps });
  console.log(`  예상 FLOPs: ${(flops.total / 1e6).toFixed(1)}M`);

  // 순전파(forward pass) 작동 여부 확인
  console.log('  순전파 확인 중...');
  const testInput = new Float32Array(targetSc * CONFIG.timeSteps);
  const rng = createRng(CONFIG.seed);
  for (let i = 0; i < testInput.length; i++) testInput[i] = (rng() - 0.5) * 2;

  const t0 = Date.now();
  const testOutput = model.forward(testInput);
  const fwdMs = Date.now() - t0;
  console.log(`  순전파 시간: ${fwdMs}ms, 출력 형태: [${testOutput.length / 2}, 2]`);
  console.log(`  샘플 키포인트 (nose): x=${testOutput[0].toFixed(3)}, y=${testOutput[1].toFixed(3)}`);

  // -----------------------------------------------------------------------
  // 4단계 - 사전 학습: 대조 학습 (시간적 일관성)
  // -----------------------------------------------------------------------
  console.log('\n[4/7] 4단계: 대조 사전 학습 중...');

  // 윈도우로부터 시간적 트리플렛(triplets) 생성
  const triplets = [];
  const nodeWindows = {};
  for (const w of windows) {
    if (!nodeWindows[w.nodeId]) nodeWindows[w.nodeId] = [];
    nodeWindows[w.nodeId].push(w);
  }

  for (const nodeId of Object.keys(nodeWindows)) {
    const nw = nodeWindows[nodeId];
    for (let i = 0; i < nw.length; i++) {
      // Positive: 인접한 윈도우 (시간적 일관성 확보)
      for (let j = i + 1; j < Math.min(i + 3, nw.length); j++) {
        // Negative: 최소 10개 이상 떨어진 윈도우
        const negStart = Math.max(0, i - 20);
        const negEnd = Math.min(nw.length, i + 20);
        for (let k = 0; k < nw.length; k++) {
          if (k >= i - 3 && k <= i + 3) continue; // 근처 윈도우 건너뜀
          triplets.push({
            anchor: nw[i],
            positive: nw[j],
            negative: nw[k],
          });
          if (triplets.length > 5000) break; // 트리플렛 수 제한
        }
        if (triplets.length > 5000) break;
      }
      if (triplets.length > 5000) break;
    }
  }

  console.log(`  시간적 트리플렛 수: ${triplets.length}`);

  if (triplets.length > 0) {
    // 지표 추적을 위해 ruvllm의 ContrastiveTrainer 사용
    const contrastiveTrainer = new ContrastiveTrainer({
      epochs: CONFIG.contrastiveEpochs,
      batchSize: CONFIG.batchSize,
      margin: CONFIG.margin,
      temperature: CONFIG.temperature,
      hardNegativeRatio: 0.5,
      learningRate: CONFIG.learningRate,
      outputPath: path.join(CONFIG.outputDir, 'contrastive'),
    });

    // 대조 학습을 위한 임베딩 생성을 위해 모델의 순전파 사용
    // 디코더 출력을 임베딩으로 사용 (17 키포인트 * 2 = 34차원)
    const sampleTriplets = triplets.slice(0, Math.min(50, triplets.length));
    for (const t of sampleTriplets) {
      const anchorEmb = Array.from(model.forward(t.anchor.input));
      const posEmb = Array.from(model.forward(t.positive.input));
      const negEmb = Array.from(model.forward(t.negative.input));
      contrastiveTrainer.addTriplet(
        `a-${t.anchor.timestamp}`, anchorEmb,
        `p-${t.positive.timestamp}`, posEmb,
        `n-${t.negative.timestamp}`, negEmb,
        false
      );
    }

    const contrastiveResult = contrastiveTrainer.train();
    console.log(`  대조 학습 손실(Loss): ${contrastiveResult.finalLoss.toFixed(6)}`);
    console.log(`  소요 시간: ${contrastiveResult.durationMs}ms`);

    // 시간적 일관성을 통해 디코더 가중치에 그래디언트 업데이트 적용
    console.log('  시간적 일관성을 위한 디코더 가중치 업데이트 적용 중...');
    const decoderLr = CONFIG.learningRate * 0.1;

    for (let epoch = 0; epoch < CONFIG.contrastiveEpochs; epoch++) {
      let epochLoss = 0;
      const shuffled = shuffleArray(sampleTriplets, epoch * 31 + 17);

      for (const t of shuffled) {
        const anchorOut = model.forward(t.anchor.input);
        const posOut = model.forward(t.positive.input);
        const negOut = model.forward(t.negative.input);

        const loss = tripletLoss(
          Array.from(anchorOut), Array.from(posOut), Array.from(negOut), CONFIG.margin
        );
        epochLoss += loss;

        if (loss > 0) {
          // 앵커를 포지티브에 가깝게, 네거티브에서 멀어지게 디코더 가중치 업데이트
          const grad = computeGradient(
            Array.from(anchorOut), Array.from(posOut), Array.from(negOut), decoderLr
          );
          // 디코더 편향(bias)에 그래디언트 적용 (단순화된 업데이트)
          for (let j = 0; j < Math.min(grad.length, model.decoder.bias.length); j++) {
            model.decoder.bias[j] += grad[j] * 0.01;
          }
        }
      }

      epochLoss /= shuffled.length || 1;
      if (CONFIG.verbose || epoch === CONFIG.contrastiveEpochs - 1) {
        console.log(`    에폭 ${epoch + 1}/${CONFIG.contrastiveEpochs}: loss=${epochLoss.toFixed(6)}`);
      }
    }
  }

  if (CONFIG.contrastiveOnly) {
    console.log('\n  --contrastive-only 플래그가 설정되어 지도 학습을 건너뜁니다.');
    await exportModel(model, CONFIG, startTime, { contrastiveOnly: true });
    return;
  }

  // -----------------------------------------------------------------------
  // 5단계: 지도 포즈 학습 (SmoothL1 + 뼈대 제약)
  // -----------------------------------------------------------------------
  console.log('\n[5/7] 5단계: 지도 포즈 학습 중...');

  // 각 윈도우에 대해 포즈 프록시 라벨 생성
  const proxyRng = createRng(CONFIG.seed + 100);
  const labeledWindows = [];
  const unlabeledWindows = [];

  for (const w of windows) {
    const proxy = generatePoseProxy(w.timestamp, w.nodeId, allVitals, proxyRng);
    if (proxy) {
      labeledWindows.push({ ...w, target: proxy.keypoints, confidence: proxy.confidence });
    } else {
      unlabeledWindows.push(w);
    }
  }

  // --max-samples가 설정된 경우 샘플 수 제한 (빠른 반복 테스트용)
  if (CONFIG.maxSamples > 0 && labeledWindows.length > CONFIG.maxSamples) {
    labeledWindows.length = CONFIG.maxSamples;
  }

  console.log(`  라벨링된 윈도우 (포즈 프록시): ${labeledWindows.length}`);
  console.log(`  라벨링되지 않은 윈도우: ${unlabeledWindows.length}`);

  if (labeledWindows.length > 0) {
    // SmoothL1 + 뼈대 제약 조건을 사용한 학습 루프
    const lr = CONFIG.learningRate;
    let bestLoss = Infinity;
    let patience = 10;
    let patienceCounter = 0;

    for (let epoch = 0; epoch < CONFIG.epochs; epoch++) {
      let epochLossH = 0;
      let epochLossB = 0;
      let epochPCK = 0;
      let nSamples = 0;

      const shuffled = shuffleArray(labeledWindows, epoch * 41 + 7);
      const batches = [];
      for (let i = 0; i < shuffled.length; i += CONFIG.batchSize) {
        batches.push(shuffled.slice(i, i + CONFIG.batchSize));
      }

      for (const batch of batches) {
        for (const sample of batch) {
          const predicted = model.forward(sample.input);
          const lossResult = model.computeLoss(predicted, sample.target, true);

          epochLossH += lossResult.smoothL1;
          epochLossB += lossResult.boneLoss;

          // PCK@20 지표 계산
          epochPCK += WiFlowModel.pck(predicted, sample.target, 0.2);
          nSamples++;

          // 디코더에 대한 그래디언트 업데이트 (단순화: 디코더 가중치 업데이트)
          const grad = model.computeLossGrad(predicted, sample.target);
          const decoderDim = model.decoder.outDim;
          const featureDim = model.decoder.inFeatures;

          // 디코더 편향 업데이트
          for (let j = 0; j < decoderDim; j++) {
            model.decoder.bias[j] -= lr * grad[j] * sample.confidence;
          }

          // 디코더 가중치 업데이트 (근사치: 미세 변동 사용)
          // 순수 JS에서 TCN/공간/어텐션 전체에 대한 역전파는 비용이 큼
          // 여기서는 디코더 전용 업데이트 + 대조 사전 학습된 특징을 사용함
          for (let j = 0; j < decoderDim; j++) {
            for (let i = 0; i < Math.min(featureDim, 48); i++) {
              model.decoder.weight[i * decoderDim + j] -= lr * grad[j] * 0.001;
            }
          }
        }
      }

      epochLossH /= nSamples || 1;
      epochLossB /= nSamples || 1;
      epochPCK /= nSamples || 1;
      const totalLoss = epochLossH + 0.2 * epochLossB;

      if (CONFIG.verbose || epoch % 5 === 0 || epoch === CONFIG.epochs - 1) {
        console.log(`    에폭 ${epoch + 1}/${CONFIG.epochs}: L_H=${epochLossH.toFixed(4)} L_B=${epochLossB.toFixed(4)} total=${totalLoss.toFixed(4)} PCK@20=${(epochPCK * 100).toFixed(1)}%`);
      }

      // 조기 종료(Early stopping) 확인
      if (totalLoss < bestLoss) {
        bestLoss = totalLoss;
        patienceCounter = 0;
      } else {
        patienceCounter++;
        if (patienceCounter >= patience) {
          console.log(`    에폭 ${epoch + 1}에서 조기 종료 (인내심 임계값=${patience} 에폭 도달)`);
          break;
        }
      }
    }
  } else {
    console.log('  경고: 생성된 포즈 프록시 라벨이 없습니다. 지도 학습을 건너뜁니다.');
  }

  // -----------------------------------------------------------------------
  // 6단계: LoRA 방(room)별 최적화 적응
  // -----------------------------------------------------------------------
  console.log('\n[6/7] 6단계: LoRA 적응 중...');

  const loraManager = new LoraManager({
    rank: CONFIG.loraRank,
    alpha: CONFIG.loraRank * 2,
    dropout: 0.1,
    targetModules: ['decoder'],
  });

  const nodeIds = [...new Set(windows.map(w => w.nodeId))];

  for (const nodeId of nodeIds) {
    console.log(`  노드 ${nodeId}에 대한 LoRA 어댑터 학습 중...`);
    const nodeAdapter = loraManager.create(
      `wiflow-node-${nodeId}`,
      { rank: CONFIG.loraRank, alpha: CONFIG.loraRank * 2, dropout: 0.1 },
      2048, // 디코더 입력 차원 (256 * 8)
      34    // 디코더 출력 차원 (17 * 2)
    );

    const nodeData = labeledWindows.filter(w => w.nodeId === nodeId);
    if (nodeData.length > 0) {
      const nodePipeline = new TrainingPipeline({
        learningRate: CONFIG.learningRate * 0.5,
        batchSize: Math.min(CONFIG.batchSize, nodeData.length),
        epochs: 5,
        scheduler: 'cosine',
        ewcLambda: 2000,
      }, nodeAdapter);

      const pipelineData = nodeData.map(w => ({
        input: Array.from(model.forward(w.input)),
        target: Array.from(w.target),
        quality: w.confidence,
      }));
      nodePipeline.addData(pipelineData);
      const nodeResult = nodePipeline.train();
      console.log(`    노드 ${nodeId}: ${nodeData.length}개 샘플, loss=${nodeResult.finalLoss.toFixed(6)}`);
    }
  }

  console.log(`  LoRA 어댑터 목록: ${loraManager.list().join(', ')}`);

  // -----------------------------------------------------------------------
  // 4 + 5단계: 양자화 및 내보내기
  // -----------------------------------------------------------------------
  await exportModel(model, CONFIG, startTime, {
    loraManager,
    labeledWindows,
    windows,
    nodeIds,
    allRawCsi,
    allVitals,
    allFeatures,
  });
}

/**
 * 학습된 모델을 내보냅니다.
 */
async function exportModel(model, config, startTime, context) {
  console.log('\n[7/7] 양자화 및 모델 내보내기 중...');

  fs.mkdirSync(config.outputDir, { recursive: true });

  // 양자화 수행
  const allWeights = model.getAllWeights();
  console.log(`  총 가중치 수: ${allWeights.length.toLocaleString()} (${(allWeights.length * 4 / 1024 / 1024).toFixed(2)} MB fp32)`);

  const quantResults = {};
  for (const bits of [2, 4, 8]) {
    const qr = quantizeWeights(allWeights, bits);
    const deq = dequantizeWeights(qr.quantized, qr.scale, qr.zeroPoint, bits, qr.numWeights);
    const rmse = quantizationQuality(allWeights, deq);
    quantResults[bits] = { ...qr, rmse };
    console.log(`  ${bits}-bit: ${qr.compressionRatio.toFixed(1)}배 압축, RMSE=${rmse.toFixed(6)}, 크기=${(qr.quantizedSize / 1024).toFixed(1)} KB`);
  }

  // SafeTensors 형식으로 내보내기
  const exporter = new ModelExporter();
  const exportData = {
    metadata: {
      name: 'wifi-densepose-wiflow',
      version: '1.0.0',
      architecture: 'wiflow-tcn-asymconv-axialattn',
      training: {
        steps: config.epochs,
        learningRate: config.learningRate,
      },
      custom: {
        inputChannels: config.subcarriers,
        timeSteps: config.timeSteps,
        numKeypoints: 17,
        numHeads: 8,
        totalParams: model.numParams(),
        paramBreakdown: model.paramBreakdown(),
        flops: estimateFLOPs({ inputChannels: config.subcarriers, timeSteps: config.timeSteps }),
        seed: config.seed,
        quantizationBits: config.quantizeBits,
      },
    },
    tensors: model.toTensorMap(),
  };

  const safetensorsBuffer = exporter.toSafeTensors(exportData);
  fs.writeFileSync(path.join(config.outputDir, 'model.safetensors'), safetensorsBuffer);
  console.log(`  SafeTensors: ${path.join(config.outputDir, 'model.safetensors')} (${(safetensorsBuffer.length / 1024).toFixed(1)} KB)`);

  // HuggingFace 설정 파일 생성
  const hfExport = exporter.toHuggingFace(exportData);
  fs.writeFileSync(path.join(config.outputDir, 'config.json'), hfExport.config);

  // JSON 형식으로 내보내기
  const jsonExport = exporter.toJSON(exportData);
  fs.writeFileSync(path.join(config.outputDir, 'model.json'), jsonExport);

  // 양자화된 모델 저장
  const quantDir = path.join(config.outputDir, 'quantized');
  fs.mkdirSync(quantDir, { recursive: true });
  for (const [bits, qr] of Object.entries(quantResults)) {
    const qPath = path.join(quantDir, `wiflow-q${bits}.bin`);
    fs.writeFileSync(qPath, Buffer.from(qr.quantized));
    console.log(`  양자화된 ${bits}-bit: ${qPath} (${(qr.quantizedSize / 1024).toFixed(1)} KB)`);
  }

  // LoRA 어댑터 저장
  if (context.loraManager) {
    const loraDir = path.join(config.outputDir, 'lora');
    fs.mkdirSync(loraDir, { recursive: true });
    for (const adapterId of context.loraManager.list()) {
      const adapter = context.loraManager.get(adapterId);
      const loraPath = path.join(loraDir, `${adapterId}.json`);
      fs.writeFileSync(loraPath, adapter.toJSON());
      console.log(`  LoRA 어댑터: ${loraPath}`);
    }
  }

  // RVF 매니페스트 생성
  const rvfPath = path.join(config.outputDir, 'model.rvf.jsonl');
  const rvfLines = [
    JSON.stringify({ type: 'metadata', ...exportData.metadata }),
    JSON.stringify({ type: 'wiflow', architecture: 'tcn-asymconv-axialattn', stages: 4 }),
    JSON.stringify({ type: 'quantization', default_bits: config.quantizeBits, variants: [2, 4, 8] }),
  ];
  fs.writeFileSync(rvfPath, rvfLines.join('\n'));

  // 학습 지표(Metrics) 저장
  const metricsPath = path.join(config.outputDir, 'training-metrics.json');
  const metrics = {
    timestamp: new Date().toISOString(),
    totalDurationMs: Date.now() - startTime,
    model: {
      architecture: 'wiflow',
      totalParams: model.numParams(),
      paramBreakdown: model.paramBreakdown(),
      flops: estimateFLOPs({ inputChannels: config.subcarriers, timeSteps: config.timeSteps }),
    },
    data: {
      rawCsiFrames: context.allRawCsi ? context.allRawCsi.length : 0,
      windows: context.windows ? context.windows.length : 0,
      labeledWindows: context.labeledWindows ? context.labeledWindows.length : 0,
      nodes: context.nodeIds || [],
    },
    quantization: Object.fromEntries(
      Object.entries(quantResults).map(([bits, qr]) => [
        `q${bits}`,
        { compressionRatio: qr.compressionRatio, rmse: qr.rmse, sizeKB: qr.quantizedSize / 1024 },
      ])
    ),
    config,
  };
  fs.writeFileSync(metricsPath, JSON.stringify(metrics, null, 2));
  console.log(`  지표 파일: ${metricsPath}`);

  const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
  console.log(`\n=== 학습 완료 (${elapsed}초 소요) ===`);
  console.log(`  출력 위치: ${config.outputDir}`);
  console.log(`  모델 크기: ${(allWeights.length * 4 / 1024 / 1024).toFixed(2)} MB (fp32), ${(quantResults[8].quantizedSize / 1024 / 1024).toFixed(2)} MB (int8)`);
}

// ---------------------------------------------------------------------------
// 실행
// ---------------------------------------------------------------------------
main().catch(err => {
  console.error('학습 실패:', err);
  process.exit(1);
});
