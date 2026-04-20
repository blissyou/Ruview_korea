#!/usr/bin/env node

/**
 * SNN-CSI 프로세서 — WiFi CSI 센싱을 위한 스파이킹 신경망(Spiking Neural Network)
 *
 * UDP를 통해 실시간 CSI 프레임(ADR-018 바이너리 형식)을 수집하고, 
 * 서브캐리어 진폭의 변화량(delta)을 STDP 온라인 학습이 적용된 128-64-8 SNN에 입력합니다.
 * 출력 뉴런은 존재 여부, 움직임, 호흡, 심박수, 위상 분산, 인원수, 낙상, RSSI에 매핑됩니다.
 *
 * 사용법:
 *   node scripts/snn-csi-processor.js [옵션]
 *
 * 옵션:
 *   --port <n>           UDP 리슨 포트 (기본값: 5006)
 *   --max-rate <n>       최대 스파이크 속도 Hz (기본값: 200)
 *   --learning-rate <n>  STDP a_plus/a_minus (기본값: 0.005)
 *   --hidden <n>         은닉층 뉴런 수 (기본값: 64)
 *   --no-learn           STDP 비활성화 (가중치 동결)
 *   --send-vectors       스파이크 벡터를 Cognitum Seed로 전달
 *   --seed-host <host>   Cognitum Seed 호스트 (기본값: localhost)
 *   --seed-port <n>      Cognitum Seed 포트 (기본값: 5007)
 *   --quiet              시각화 억제, JSON만 출력
 *
 * 요구 사항: @ruvector/spiking-neural (내장 패키지 또는 npm 설치 필요)
 *
 * ADR-074: CSI 센싱을 위한 스파이킹 신경망
 */

'use strict';

const dgram = require('dgram');
const path = require('path');

// ---------------------------------------------------------------------------
// spiking-neural 확인: npm 설치 여부 확인 후 없으면 내장(vendor) 패키지 사용
// ---------------------------------------------------------------------------
let snn_lib;
try {
  snn_lib = require('@ruvector/spiking-neural');
} catch {
  try {
    snn_lib = require(path.resolve(
      __dirname, '..', 'vendor', 'ruvector', 'npm', 'packages', 'spiking-neural', 'src', 'index.js'
    ));
  } catch {
    // 로컬에 src/index.js가 없으면 다시 내보내기(re-export)를 지원하는 CLI로 대체
    snn_lib = require(path.resolve(
      __dirname, '..', 'vendor', 'ruvector', 'npm', 'packages', 'spiking-neural', 'bin', 'cli.js'
    ));
  }
}

const { createFeedforwardSNN, rateEncoding, SIMDOps, version: snnVersion } = snn_lib;

// ---------------------------------------------------------------------------
// CLI 인자 파싱
// ---------------------------------------------------------------------------
function parseArgs() {
  const args = process.argv.slice(2);
  const opts = {
    port: 5006,
    maxRate: 200,
    learningRate: 0.005,
    hidden: 64,
    learn: true,
    sendVectors: false,
    seedHost: 'localhost',
    seedPort: 5007,
    quiet: false,
  };
  for (let i = 0; i < args.length; i++) {
    switch (args[i]) {
      case '--port':        opts.port = parseInt(args[++i], 10); break;
      case '--max-rate':    opts.maxRate = parseInt(args[++i], 10); break;
      case '--learning-rate': opts.learningRate = parseFloat(args[++i]); break;
      case '--hidden':      opts.hidden = parseInt(args[++i], 10); break;
      case '--no-learn':    opts.learn = false; break;
      case '--send-vectors': opts.sendVectors = true; break;
      case '--seed-host':   opts.seedHost = args[++i]; break;
      case '--seed-port':   opts.seedPort = parseInt(args[++i], 10); break;
      case '--quiet':       opts.quiet = true; break;
      case '--help': case '-h':
        console.log(`SNN-CSI 프로세서 (spiking-neural v${snnVersion || '?'})`);
        console.log('사용법: node scripts/snn-csi-processor.js [옵션]');
        console.log('  --port <n>           UDP 리슨 포트 (기본값: 5006)');
        console.log('  --max-rate <n>       최대 스파이크 속도 Hz (기본값: 200)');
        console.log('  --learning-rate <n>  STDP 속도 (기본값: 0.005)');
        console.log('  --hidden <n>         은닉 뉴런 수 (기본값: 64)');
        console.log('  --no-learn           STDP 가중치 동결');
        console.log('  --send-vectors       Cognitum Seed로 데이터 전달');
        console.log('  --seed-host <host>   Seed 호스트 (기본값: localhost)');
        console.log('  --seed-port <n>      Seed 포트 (기본값: 5007)');
        console.log('  --quiet              JSON 형식으로만 출력');
        process.exit(0);
    }
  }
  return opts;
}

// ---------------------------------------------------------------------------
// ADR-018 바이너리 프레임 파서
// ---------------------------------------------------------------------------
const HEADER_SIZE = 20;

function parseFrame(buf) {
  if (buf.length < HEADER_SIZE) return null;

  const magic = buf.readUInt32LE(0);
  // ADR-018 매직 넘버: 0xC5110001 (원시 CSI), 0xC5110002 (생체지표), 0xC5110003 (특징 벡터)
  if (magic !== 0xC5110001 && magic !== 0xC5110002 && magic !== 0xC5110003) return null;

  const version = buf.readUInt8(2);
  const flags = buf.readUInt8(3);
  const timestamp = buf.readUInt32LE(4);
  const frequency = buf.readUInt32LE(8);
  const rssi = buf.readInt8(12);
  const noiseFloor = buf.readInt8(13);
  const numSubcarriers = buf.readUInt16LE(14);
  const nodeId = buf.readUInt16LE(16);
  const seqNum = buf.readUInt16LE(18);

  const expectedPayload = numSubcarriers * 4; // 서브캐리어당 2바이트 I + 2바이트 Q
  if (buf.length < HEADER_SIZE + expectedPayload) {
    // 대체 수단: 서브캐리어당 2바이트(진폭 전용) 시도
    if (buf.length >= HEADER_SIZE + numSubcarriers * 2) {
      const amplitudes = new Float32Array(numSubcarriers);
      for (let i = 0; i < numSubcarriers; i++) {
        amplitudes[i] = buf.readInt16LE(HEADER_SIZE + i * 2);
      }
      return { timestamp, frequency, rssi, noiseFloor, numSubcarriers, nodeId, seqNum, amplitudes };
    }
    return null;
  }

  // I/Q 파싱 및 진폭 계산
  const amplitudes = new Float32Array(numSubcarriers);
  for (let i = 0; i < numSubcarriers; i++) {
    const offset = HEADER_SIZE + i * 4;
    const real = buf.readInt16LE(offset);
    const imag = buf.readInt16LE(offset + 2);
    amplitudes[i] = Math.sqrt(real * real + imag * imag);
  }

  return { timestamp, frequency, rssi, noiseFloor, numSubcarriers, nodeId, seqNum, amplitudes };
}

// ---------------------------------------------------------------------------
// SNN 설정
// ---------------------------------------------------------------------------
const INPUT_NEURONS = 128;
const OUTPUT_NEURONS = 8;

const OUTPUT_LABELS = [
  'presence', 'motion', 'breathing', 'heart_rate',
  'phase_var', 'persons', 'fall', 'rssi'
];

function createCSISnn(opts) {
  const snn = createFeedforwardSNN([INPUT_NEURONS, opts.hidden, OUTPUT_NEURONS], {
    dt: 1.0,
    tau: 20.0,
    v_rest: -70.0,
    v_reset: -75.0,
    v_thresh: -50.0,
    resistance: 10.0,
    a_plus: opts.learningRate,
    a_minus: opts.learningRate * 0.6, // 안정성을 위해 LTP > LTD 비대칭 적용
    w_min: 0.0,
    w_max: 1.0,
    init_weight: 0.3,
    init_std: 0.05,
    lateral_inhibition: true,
    inhibition_strength: 15.0,
  });
  return snn;
}

// ---------------------------------------------------------------------------
// 진폭 변화량(Delta) 추적 및 정규화
// ---------------------------------------------------------------------------
class DeltaTracker {
  constructor(size) {
    this.size = size;
    this.prev = null;
    this.maxDelta = 1.0; // 적응형 정규화 상한선
    this.ewmaMaxDelta = 1.0;
  }

  /**
   * 새 프레임으로부터 정규화된 진폭 변화량을 계산합니다.
   * INPUT_NEURONS 길이의 Float32Array를 반환합니다 (서브캐리어가 부족하면 0으로 채움).
   */
  update(amplitudes) {
    const n = Math.min(amplitudes.length, this.size);
    const deltas = new Float32Array(this.size);

    if (this.prev === null) {
      this.prev = new Float32Array(amplitudes);
      return deltas; // 첫 프레임: 변화량 0 (비교군 없음)
    }

    let frameMax = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.abs(amplitudes[i] - this.prev[i]);
      deltas[i] = d;
      if (d > frameMax) frameMax = d;
    }

    // EWMA(지수 가중 이동 평균)를 사용한 적응형 정규화 업데이트
    if (frameMax > 0) {
      this.ewmaMaxDelta = 0.95 * this.ewmaMaxDelta + 0.05 * frameMax;
      this.maxDelta = Math.max(this.ewmaMaxDelta, 1.0);
    }

    // [0, 1] 범위로 정규화
    for (let i = 0; i < this.size; i++) {
      deltas[i] = Math.min(deltas[i] / this.maxDelta, 1.0);
    }

    // 다음 변화량 계산을 위해 현재 진폭 저장
    this.prev = new Float32Array(amplitudes);

    return deltas;
  }
}

// ---------------------------------------------------------------------------
// 스파이크 속도 스무더 (출력값에 지수 가중 이동 평균 적용)
// ---------------------------------------------------------------------------
class OutputSmoother {
  constructor(size, alpha) {
    this.size = size;
    this.alpha = alpha; // 부드러운 정도 (0.1 = 느림, 0.5 = 빠름)
    this.smoothed = new Float32Array(size);
  }

  update(raw) {
    for (let i = 0; i < this.size; i++) {
      this.smoothed[i] = this.alpha * raw[i] + (1 - this.alpha) * this.smoothed[i];
    }
    return this.smoothed;
  }
}

// ---------------------------------------------------------------------------
// ASCII 시각화
// ---------------------------------------------------------------------------
const BAR_CHARS = ' .:;+=xX#@';

function renderBar(value, maxWidth) {
  const clamped = Math.min(Math.max(value, 0), 1);
  const filled = Math.round(clamped * maxWidth);
  const charIdx = Math.min(Math.floor(clamped * (BAR_CHARS.length - 1)), BAR_CHARS.length - 1);
  return BAR_CHARS[charIdx].repeat(filled).padEnd(maxWidth);
}

function renderVisualization(outputSmoothed, stats, frameCount, opts) {
  const lines = [];
  lines.push('');
  lines.push(`--- SNN-CSI 프로세서 (프레임 #${frameCount}) ---`);
  lines.push(`  네트워크: ${INPUT_NEURONS}-${opts.hidden}-${OUTPUT_NEURONS}  |  STDP 학습: ${opts.learn ? 'ON' : 'OFF'}  |  스파이크 합계: ${stats.totalSpikes}`);
  lines.push('');
  lines.push('  출력 활동성(Activity):');

  // 상대적 크기 조절을 위해 최대값 찾기
  const maxVal = Math.max(...outputSmoothed, 0.001);

  for (let i = 0; i < OUTPUT_NEURONS; i++) {
    const norm = outputSmoothed[i] / maxVal;
    const bar = renderBar(norm, 30);
    const raw = outputSmoothed[i].toFixed(2).padStart(6);
    lines.push(`    ${OUTPUT_LABELS[i].padEnd(12)} |${bar}| ${raw}`);
  }

  lines.push('');

  // 은닉층 활동성 히트맵 (한 줄 표시)
  const hiddenActivity = stats.hiddenSpikes || [];
  let heatmap = '  은닉층: ';
  for (let i = 0; i < Math.min(opts.hidden, 64); i++) {
    const val = hiddenActivity[i] || 0;
    const charIdx = Math.min(Math.floor(val * (BAR_CHARS.length - 1)), BAR_CHARS.length - 1);
    heatmap += BAR_CHARS[Math.max(charIdx, 0)];
  }
  lines.push(heatmap);

  // 가중치 통계
  if (stats.weightMean !== undefined) {
    lines.push(`  가중치: 평균=${stats.weightMean.toFixed(3)}  최소=${stats.weightMin.toFixed(3)}  최대=${stats.weightMax.toFixed(3)}`);
  }

  lines.push('');

  // 화면을 지우고 출력 (ANSI 이스케이프 코드)
  process.stdout.write('\x1b[2J\x1b[H');
  process.stdout.write(lines.join('\n'));
}

// ---------------------------------------------------------------------------
// 메인 처리 루프
// ---------------------------------------------------------------------------
function main() {
  const opts = parseArgs();

  console.log(`SNN-CSI 프로세서`);
  console.log(`  spiking-neural 버전: ${snnVersion || '알 수 없음'}`);
  console.log(`  네트워크 구조: ${INPUT_NEURONS} -> ${opts.hidden} -> ${OUTPUT_NEURONS}`);
  console.log(`  시냅스 수: ${INPUT_NEURONS * opts.hidden + opts.hidden * OUTPUT_NEURONS}`);
  console.log(`  STDP 학습: ${opts.learn ? `ON (lr=${opts.learningRate})` : 'OFF (동결됨)'}`);
  console.log(`  측면 억제(Lateral inhibition): ON (강도=15.0)`);
  console.log(`  UDP 포트 ${opts.port}에서 대기 중...`);
  console.log('');

  const snn = createCSISnn(opts);
  const deltaTracker = new DeltaTracker(INPUT_NEURONS);
  const smoother = new OutputSmoother(OUTPUT_NEURONS, 0.3);

  let frameCount = 0;
  let totalSpikes = 0;
  const SIM_STEPS_PER_FRAME = 5; // CSI 프레임당 5ms의 SNN 시뮬레이션 실행

  // 선택 사항: Cognitum Seed 포워딩 소켓
  let seedSocket = null;
  if (opts.sendVectors) {
    seedSocket = dgram.createSocket('udp4');
    console.log(`  스파이크 벡터를 ${opts.seedHost}:${opts.seedPort}로 전달합니다.`);
  }

  // UDP 리스너 설정
  const server = dgram.createSocket('udp4');

  server.on('message', (msg, rinfo) => {
    const frame = parseFrame(msg);
    if (!frame) return;

    frameCount++;

    // 진폭 변화량 계산
    const deltas = deltaTracker.update(frame.amplitudes);

    // 한 프레임에 대해 여러 단계의 시뮬레이션 단계 실행
    let frameSpikes = 0;
    const outputAccum = new Float32Array(OUTPUT_NEURONS);

    for (let t = 0; t < SIM_STEPS_PER_FRAME; t++) {
      // 변화량을 푸아송 스파이크(Poisson spikes)로 속도 인코딩(Rate-encode)
      const inputSpikes = rateEncoding(deltas, 1.0, opts.maxRate);

      // SNN 단계 진행 (가중치가 고정되지 않은 경우 내부에서 STDP 학습 발생)
      frameSpikes += snn.step(inputSpikes);

      // 출력값 누적
      const output = snn.getOutput();
      for (let i = 0; i < OUTPUT_NEURONS; i++) {
        outputAccum[i] += output[i];
      }
    }

    totalSpikes += frameSpikes;

    // 누적된 출력을 시뮬레이션 단계 수로 정규화
    for (let i = 0; i < OUTPUT_NEURONS; i++) {
      outputAccum[i] /= SIM_STEPS_PER_FRAME;
    }

    // 출력 스무딩 처리
    const smoothed = smoother.update(outputAccum);

    // 네트워크 통계 획득
    const netStats = snn.getStats();
    const stats = {
      totalSpikes: frameSpikes,
      hiddenSpikes: [],
      weightMean: 0,
      weightMin: 0,
      weightMax: 0,
    };

    // 사용 가능한 경우 은닉층 스파이크 정보 추출
    if (netStats.layers && netStats.layers.length > 1) {
      const hiddenLayer = netStats.layers[1];
      if (hiddenLayer.neurons) {
        // 스파이크 횟수로부터 대략적인 활동 벡터 구축
        // API는 개별 뉴런이 아닌 집계된 횟수만 제공하므로 출력으로 근사치 계산
        stats.hiddenSpikes = new Array(opts.hidden).fill(0);
        stats.hiddenSpikes[0] = hiddenLayer.neurons.spike_count > 0 ? 1 : 0;
      }
      if (netStats.layers[0] && netStats.layers[0].synapses) {
        stats.weightMean = netStats.layers[0].synapses.mean;
        stats.weightMin = netStats.layers[0].synapses.min;
        stats.weightMax = netStats.layers[0].synapses.max;
      }
    }

    // 시각화 또는 JSON 출력
    if (opts.quiet) {
      const result = {
        frame: frameCount,
        timestamp: frame.timestamp,
        nodeId: frame.nodeId,
        channel: Math.round((frame.frequency - 2407) / 5),
        subcarriers: frame.numSubcarriers,
        rssi: frame.rssi,
        spikes: frameSpikes,
        output: {},
      };
      for (let i = 0; i < OUTPUT_NEURONS; i++) {
        result.output[OUTPUT_LABELS[i]] = parseFloat(smoothed[i].toFixed(3));
      }
      console.log(JSON.stringify(result));
    } else {
      renderVisualization(smoothed, stats, frameCount, opts);
    }

    // 스파이크 벡터를 Cognitum Seed로 전달
    if (seedSocket) {
      const vectorBuf = Buffer.alloc(4 + OUTPUT_NEURONS * 4); // 4바이트 헤더 + float32 배열
      vectorBuf.writeUInt16LE(0x534E, 0); // 'SN' 매직 넘버
      vectorBuf.writeUInt8(OUTPUT_NEURONS, 2);
      vectorBuf.writeUInt8(frame.nodeId & 0xFF, 3);
      for (let i = 0; i < OUTPUT_NEURONS; i++) {
        vectorBuf.writeFloatLE(smoothed[i], 4 + i * 4);
      }
      seedSocket.send(vectorBuf, opts.seedPort, opts.seedHost);
    }
  });

  server.on('error', (err) => {
    console.error(`UDP 오류: ${err.message}`);
    server.close();
    process.exit(1);
  });

  server.bind(opts.port, () => {
    console.log(`UDP 포트 ${opts.port}에서 CSI 프레임 수신 중`);
  });

  // 주기적 가중치 감쇄 (Weight decay, 드리프트 방지) — 1초마다
  if (opts.learn) {
    setInterval(() => {
      // 가중치 감쇄는 SNN의 w_min/w_max 클램핑과 
      // 균형 잡힌 LTP/LTD 비율에 의해 암시적으로 적용됩니다. 현재는 추가 감쇄가 불필요합니다.
      // 향후 계획: 드리프트가 관찰되면 가중치를 순회하며 0.999를 곱함.
    }, 1000);
  }

  // 주기적 통계 덤프 (10초마다)
  setInterval(() => {
    if (opts.quiet) return;
    const stats = snn.getStats();
    const uptimeSec = Math.floor(process.uptime());
    const fps = frameCount > 0 ? (frameCount / uptimeSec).toFixed(1) : '0.0';
    process.stderr.write(
      `[${uptimeSec}s] frames=${frameCount} fps=${fps} totalSpikes=${totalSpikes} ` +
      `mem=${Math.round(process.memoryUsage().heapUsed / 1024)}KB\n`
    );
  }, 10000);

  // 정상 종료 처리
  process.on('SIGINT', () => {
    console.log('\n\nSNN-CSI 프로세서를 종료합니다...');
    const stats = snn.getStats();
    console.log(`  총 처리된 프레임 수: ${frameCount}`);
    console.log(`  총 스파이크 수: ${totalSpikes}`);
    if (stats.layers && stats.layers[0] && stats.layers[0].synapses) {
      const w = stats.layers[0].synapses;
      console.log(`  최종 가중치: 평균=${w.mean.toFixed(3)} 최소=${w.min.toFixed(3)} 최대=${w.max.toFixed(3)}`);
    }
    server.close();
    if (seedSocket) seedSocket.close();
    process.exit(0);
  });
}

main();
