#!/usr/bin/env node
/**
 * RuView RF 룸 스캐너 — 실시간 CSI 스펙트럼 분석기
 *
 * ESP32 노드로부터 UDP를 통해 ADR-018 CSI 프레임을 수신하여, 방 안의 실시간 RF 맵을 구축합니다.
 * 이를 통해 음영 구역(금속), 정적 반사체, 동적 서브캐리어(사람/움직임), 
 * 그리고 노드 간 상관관계를 시각화합니다.
 *
 * 사용법:
 *   node scripts/rf-scan.js
 *   node scripts/rf-scan.js --port 5006 --duration 30
 *   node scripts/rf-scan.js --json
 *
 * ADR 문서: docs/adr/ADR-073-multifrequency-mesh-scan.md
 */

'use strict';

const dgram = require('dgram');
const { parseArgs } = require('util');

// ---------------------------------------------------------------------------
// CLI 설정
// ---------------------------------------------------------------------------
const { values: args } = parseArgs({
  options: {
    port:     { type: 'string', short: 'p', default: '5006' },
    bind:     { type: 'string', short: 'b', default: '0.0.0.0' },
    duration: { type: 'string', short: 'd' },
    json:     { type: 'boolean', default: false },
    interval: { type: 'string', short: 'i', default: '2000' },
  },
  strict: true,
});

const PORT = parseInt(args.port, 10);
const DURATION_MS = args.duration ? parseInt(args.duration, 10) * 1000 : null;
const INTERVAL_MS = parseInt(args.interval, 10);
const JSON_OUTPUT = args.json;

// ---------------------------------------------------------------------------
// ADR-018 패킷 상수
// ---------------------------------------------------------------------------
const CSI_MAGIC     = 0xC5110001;
const VITALS_MAGIC  = 0xC5110002;
const FEATURE_MAGIC = 0xC5110003;
const FUSED_MAGIC   = 0xC5110004;
const HEADER_SIZE   = 20;

// 스펙트럼 시각화 문자 (8단계)
const BARS = ['\u2581', '\u2582', '\u2583', '\u2584', '\u2585', '\u2586', '\u2587', '\u2588'];

// 서브캐리어 유형 마커
const TYPE_WALL      = '.';
const TYPE_PERSON    = '^';
const TYPE_REFLECTOR = '#';
const TYPE_NULL      = '_';
const TYPE_UNKNOWN   = ' ';

// 임계값 (Thresholds)
const NULL_THRESHOLD      = 2.0;    // 이 진폭 미만 = 음영(null) 서브캐리어
const DYNAMIC_VAR_THRESH  = 0.15;   // 이 분산 초과 = 동적 (사람/움직임)
const STRONG_AMP_THRESH   = 0.85;   // 이 정규화 진폭 초과 = 강한 반사체
const COHERENCE_THRESH    = 0.7;    // 이 위상 일관성 초과 = 가시선(Line-of-sight)

// ---------------------------------------------------------------------------
// 노드별 상태 관리
// ---------------------------------------------------------------------------
class NodeState {
  constructor(nodeId) {
    this.nodeId = nodeId;
    this.address = null;
    this.channel = 0;
    this.freqMhz = 0;
    this.rssi = 0;
    this.noiseFloor = 0;
    this.nSubcarriers = 0;
    this.frameCount = 0;
    this.firstFrameMs = Date.now();
    this.lastFrameMs = Date.now();

    // 서브캐리어별 이동 상태
    this.amplitudes = new Float64Array(256);
    this.phases = new Float64Array(256);
    this.ampHistory = [];      // 진폭 스냅샷 순환 버퍼
    this.phaseHistory = [];    // 위상 스냅샷 순환 버퍼
    this.historyMaxLen = 50;   // 5 fps 기준 약 10초

    // 서브캐리어별 Welford 분산 계산
    this.ampMean  = new Float64Array(256);
    this.ampM2    = new Float64Array(256);
    this.ampCount = new Uint32Array(256);

    // 최신 생체 지표
    this.vitals = null;
    this.features = null;
  }

  get fps() {
    const elapsed = (this.lastFrameMs - this.firstFrameMs) / 1000;
    return elapsed > 0 ? this.frameCount / elapsed : 0;
  }

  // 주파수로부터 채널 번호 도출
  channelFromFreq() {
    if (this.freqMhz >= 2412 && this.freqMhz <= 2484) {
      if (this.freqMhz === 2484) return 14;
      return Math.round((this.freqMhz - 2412) / 5) + 1;
    }
    if (this.freqMhz >= 5180) {
      return Math.round((this.freqMhz - 5000) / 5);
    }
    return 0;
  }

  updateAmplitudes(amplitudes, phases) {
    const n = amplitudes.length;
    this.nSubcarriers = n;

    for (let i = 0; i < n; i++) {
      this.amplitudes[i] = amplitudes[i];
      this.phases[i] = phases[i];

      // Welford 온라인 분산 알고리즘
      this.ampCount[i]++;
      const delta = amplitudes[i] - this.ampMean[i];
      this.ampMean[i] += delta / this.ampCount[i];
      const delta2 = amplitudes[i] - this.ampMean[i];
      this.ampM2[i] += delta * delta2;
    }

    // 히스토리 스냅샷 저장
    this.ampHistory.push(Float64Array.from(amplitudes));
    this.phaseHistory.push(Float64Array.from(phases));
    if (this.ampHistory.length > this.historyMaxLen) {
      this.ampHistory.shift();
      this.phaseHistory.shift();
    }
  }

  getVariance(i) {
    return this.ampCount[i] > 1 ? this.ampM2[i] / (this.ampCount[i] - 1) : 0;
  }

  // 서브캐리어 분류
  classify() {
    const n = this.nSubcarriers;
    if (n === 0) return { nulls: [], dynamic: [], reflectors: [], walls: [] };

    // 정규화를 위한 최대 진폭 찾기
    let maxAmp = 0;
    for (let i = 0; i < n; i++) {
      if (this.amplitudes[i] > maxAmp) maxAmp = this.amplitudes[i];
    }
    if (maxAmp === 0) maxAmp = 1;

    const nulls = [];
    const dynamic = [];
    const reflectors = [];
    const walls = [];

    for (let i = 0; i < n; i++) {
      const normAmp = this.amplitudes[i] / maxAmp;
      const variance = this.getVariance(i);

      if (this.amplitudes[i] < NULL_THRESHOLD) {
        nulls.push(i);
      } else if (variance > DYNAMIC_VAR_THRESH) {
        dynamic.push(i);
      } else if (normAmp > STRONG_AMP_THRESH) {
        reflectors.push(i);
      } else {
        walls.push(i);
      }
    }

    return { nulls, dynamic, reflectors, walls };
  }

  getTypeMap() {
    const n = this.nSubcarriers;
    const types = new Array(n).fill(TYPE_UNKNOWN);
    const { nulls, dynamic, reflectors, walls } = this.classify();

    for (const i of nulls) types[i] = TYPE_NULL;
    for (const i of dynamic) types[i] = TYPE_PERSON;
    for (const i of reflectors) types[i] = TYPE_REFLECTOR;
    for (const i of walls) types[i] = TYPE_WALL;

    return types;
  }

  getSpectrumBar() {
    const n = this.nSubcarriers;
    if (n === 0) return '';

    let maxAmp = 0;
    for (let i = 0; i < n; i++) {
      if (this.amplitudes[i] > maxAmp) maxAmp = this.amplitudes[i];
    }
    if (maxAmp === 0) maxAmp = 1;

    let bar = '';
    for (let i = 0; i < n; i++) {
      const level = Math.floor((this.amplitudes[i] / maxAmp) * 7.99);
      bar += BARS[Math.max(0, Math.min(7, level))];
    }
    return bar;
  }
}

// ---------------------------------------------------------------------------
// 전역 상태
// ---------------------------------------------------------------------------
const nodes = new Map();           // nodeId -> NodeState
const startTime = Date.now();
let totalFrames = 0;

// ---------------------------------------------------------------------------
// 패킷 파싱
// ---------------------------------------------------------------------------
function parseCSIFrame(buf) {
  if (buf.length < HEADER_SIZE) return null;

  const magic = buf.readUInt32LE(0);
  if (magic !== CSI_MAGIC) return null;

  const nodeId       = buf.readUInt8(4);
  const nAntennas    = buf.readUInt8(5) || 1;
  const nSubcarriers = buf.readUInt16LE(6);
  const freqMhz      = buf.readUInt32LE(8);
  const seq          = buf.readUInt32LE(12);
  const rssi         = buf.readInt8(16);
  const noiseFloor   = buf.readInt8(17);

  const iqLen = nSubcarriers * nAntennas * 2;
  if (buf.length < HEADER_SIZE + iqLen) return null;

  // I/Q 쌍으로부터 진폭과 위상 추출
  const amplitudes = new Float64Array(nSubcarriers);
  const phases = new Float64Array(nSubcarriers);

  for (let sc = 0; sc < nSubcarriers; sc++) {
    // 기본 분석을 위해 첫 번째 안테나 사용
    const offset = HEADER_SIZE + sc * 2;
    const I = buf.readInt8(offset);
    const Q = buf.readInt8(offset + 1);
    amplitudes[sc] = Math.sqrt(I * I + Q * Q);
    phases[sc] = Math.atan2(Q, I);
  }

  return {
    nodeId, nAntennas, nSubcarriers, freqMhz, seq, rssi, noiseFloor,
    amplitudes, phases,
  };
}

function parseVitalsPacket(buf) {
  if (buf.length < 32) return null;

  const magic = buf.readUInt32LE(0);
  if (magic !== VITALS_MAGIC && magic !== FUSED_MAGIC) return null;

  const nodeId        = buf.readUInt8(4);
  const flags         = buf.readUInt8(5);
  const breathingRate = buf.readUInt16LE(6) / 100;
  const heartrate     = buf.readUInt32LE(8) / 10000;
  const rssi          = buf.readInt8(12);
  const nPersons      = buf.readUInt8(13);
  const motionEnergy  = buf.readFloatLE(16);
  const presenceScore = buf.readFloatLE(20);
  const timestampMs   = buf.readUInt32LE(24);

  return {
    nodeId, flags,
    presence: !!(flags & 0x01),
    fall: !!(flags & 0x02),
    motion: !!(flags & 0x04),
    breathingRate, heartrate, rssi, nPersons,
    motionEnergy, presenceScore, timestampMs,
    isFused: magic === FUSED_MAGIC,
  };
}

function parseFeaturePacket(buf) {
  if (buf.length < 48) return null;

  const magic = buf.readUInt32LE(0);
  if (magic !== FEATURE_MAGIC) return null;

  const nodeId = buf.readUInt8(4);
  const seq    = buf.readUInt16LE(6);
  const features = [];
  for (let i = 0; i < 8; i++) {
    features.push(buf.readFloatLE(12 + i * 4));
  }

  return { nodeId, seq, features };
}

function handlePacket(buf, rinfo) {
  // 가장 흔한 CSI 프레임부터 시도
  if (buf.length >= 4) {
    const magic = buf.readUInt32LE(0);

    if (magic === CSI_MAGIC) {
      const frame = parseCSIFrame(buf);
      if (!frame) return;

      totalFrames++;
      let node = nodes.get(frame.nodeId);
      if (!node) {
        node = new NodeState(frame.nodeId);
        nodes.set(frame.nodeId, node);
      }

      node.address = rinfo.address;
      node.freqMhz = frame.freqMhz;
      node.channel = node.channelFromFreq();
      node.rssi = frame.rssi;
      node.noiseFloor = frame.noiseFloor;
      node.frameCount++;
      node.lastFrameMs = Date.now();
      node.updateAmplitudes(frame.amplitudes, frame.phases);
      return;
    }

    if (magic === VITALS_MAGIC || magic === FUSED_MAGIC) {
      const vitals = parseVitalsPacket(buf);
      if (!vitals) return;

      let node = nodes.get(vitals.nodeId);
      if (!node) {
        node = new NodeState(vitals.nodeId);
        nodes.set(vitals.nodeId, node);
      }
      node.vitals = vitals;
      return;
    }

    if (magic === FEATURE_MAGIC) {
      const feat = parseFeaturePacket(buf);
      if (!feat) return;

      let node = nodes.get(feat.nodeId);
      if (!node) {
        node = new NodeState(feat.nodeId);
        nodes.set(feat.nodeId, node);
      }
      node.features = feat;
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// 노드 간 분석
// ---------------------------------------------------------------------------
function computeCrossNodeCorrelation() {
  const nodeList = [...nodes.values()].filter(n => n.nSubcarriers > 0);
  if (nodeList.length < 2) return null;

  const n0 = nodeList[0];
  const n1 = nodeList[1];
  const len = Math.min(n0.nSubcarriers, n1.nSubcarriers);

  // 진폭 벡터의 피어슨 상관관계
  let sumXY = 0, sumX = 0, sumY = 0, sumX2 = 0, sumY2 = 0;
  for (let i = 0; i < len; i++) {
    const x = n0.amplitudes[i];
    const y = n1.amplitudes[i];
    sumX += x; sumY += y;
    sumXY += x * y;
    sumX2 += x * x;
    sumY2 += y * y;
  }

  const denom = Math.sqrt((len * sumX2 - sumX * sumX) * (len * sumY2 - sumY * sumY));
  const correlation = denom > 0 ? (len * sumXY - sumX * sumY) / denom : 0;

  // 노드 간 위상 일관성(Phase coherence)
  let coherenceSum = 0;
  for (let i = 0; i < len; i++) {
    const phaseDiff = n0.phases[i] - n1.phases[i];
    coherenceSum += Math.cos(phaseDiff);
  }
  const phaseCoherence = len > 0 ? coherenceSum / len : 0;

  // 일치하는 음영 구역(nulls) 수 계산
  const c0 = n0.classify();
  const c1 = n1.classify();
  const nullSet0 = new Set(c0.nulls);
  const sharedNulls = c1.nulls.filter(i => nullSet0.has(i));

  return {
    correlation: correlation.toFixed(3),
    phaseCoherence: phaseCoherence.toFixed(3),
    los: phaseCoherence > COHERENCE_THRESH ? 'LINE-OF-SIGHT' : 'MULTIPATH',
    sharedNulls: sharedNulls.length,
    uniqueNulls0: c0.nulls.length - sharedNulls.length,
    uniqueNulls1: c1.nulls.length - sharedNulls.length,
  };
}

// ---------------------------------------------------------------------------
// 화면 렌더링
// ---------------------------------------------------------------------------
function buildProgressBar(value, max, width) {
  const filled = Math.round((value / max) * width);
  return '\u2588'.repeat(Math.min(filled, width)) +
         '\u2591'.repeat(Math.max(0, width - filled));
}

function renderASCII() {
  const lines = [];
  const nodeList = [...nodes.values()].filter(n => n.nSubcarriers > 0);

  if (nodeList.length === 0) {
    lines.push(`=== RUVIEW RF 스캔 === UDP :${PORT} 대기 중 ... 아직 데이터 없음`);
    lines.push('ESP32 노드로부터 CSI 프레임을 기다리고 있습니다...');
    lines.push(`경과 시간: ${((Date.now() - startTime) / 1000).toFixed(0)}초 | 총 프레임: ${totalFrames}`);
    return lines.join('\n');
  }

  for (const node of nodeList) {
    const ch = node.channel || '?';
    const freq = node.freqMhz || '?';
    lines.push(`=== RUVIEW RF 스캔 -- 채널 ${ch} (${freq} MHz) ===`);
    lines.push(`노드 ${node.nodeId} (${node.address || '?'}) | ${node.fps.toFixed(1)} fps | RSSI ${node.rssi} dBm | 노이즈 ${node.noiseFloor} dBm`);

    // 스펙트럼 바
    const spectrum = node.getSpectrumBar();
    if (spectrum.length > 0) {
      lines.push(`스펙트럼: ${spectrum}`);

      // 유형 맵
      const types = node.getTypeMap();
      lines.push(`유형:     ${types.join('')}`);
      lines.push(`          ${TYPE_WALL} 벽(정적)  ${TYPE_PERSON} 사람(동적)  ${TYPE_REFLECTOR} 반사체  ${TYPE_NULL} 음영(금속)`);
    }

    // 분류 요약
    const cls = node.classify();
    lines.push('');
    lines.push(`객체: ${cls.nulls.length}개 음영 구역(금속) | ${cls.dynamic.length}개 동적 영역(사람/움직임) | ${cls.reflectors.length}개 강한 반사체 | ${cls.walls.length}개 정적 객체`);

    const nullPct = node.nSubcarriers > 0
      ? ((cls.nulls.length / node.nSubcarriers) * 100).toFixed(0)
      : '0';
    lines.push(`음영률:   서브캐리어의 ${nullPct}%가 차단됨`);

    // 생체 지표
    if (node.vitals) {
      const v = node.vitals;
      const presenceBar = buildProgressBar(v.presenceScore, 1, 10);
      const motionBar = buildProgressBar(Math.min(v.motionEnergy, 1), 1, 10);
      const position = v.presenceScore > 0.5 ? '중앙(CENTERED)' : v.presenceScore > 0.2 ? '주변(PERIPHERAL)' : '비어있음';

      lines.push(`인원 상태: ${position} | 호흡 ${v.breathingRate.toFixed(0)} BPM | 심박 ${v.heartrate.toFixed(0)} BPM | 움직임 ${v.motion ? '높음' : '낮음'}${v.fall ? ' | !! 낙상 감지 !!' : ''}`);
      lines.push(`생체 지표: ${presenceBar} ${v.presenceScore.toFixed(2)} 존재 | ${motionBar} ${v.motionEnergy.toFixed(2)} 움직임 | ${v.nPersons}명 감지`);
    } else {
      lines.push('인원 상태: (생체 지표 패킷 대기 중)');
    }

    // 특징 벡터
    if (node.features) {
      const fv = node.features.features.map(f => f.toFixed(3)).join(', ');
      lines.push(`특징 벡터: [${fv}]`);
    }

    lines.push('');
  }

  // 노드 간 분석
  if (nodeList.length >= 2) {
    const cross = computeCrossNodeCorrelation();
    if (cross) {
      lines.push('--- 노드 간 상관 분석 ---');
      lines.push(`상관관계: ${cross.correlation} | 위상 일관성: ${cross.phaseCoherence} | ${cross.los}`);
      lines.push(`음영 구역: ${cross.sharedNulls}개 공유 | 노드-0 전용 ${cross.uniqueNulls0}개 | 노드-1 전용 ${cross.uniqueNulls1}개`);
      lines.push('');
    }
  }

  // 요약 라인
  const elapsed = ((Date.now() - startTime) / 1000).toFixed(0);
  lines.push(`경과 시간: ${elapsed}초 | 총 프레임: ${totalFrames} | 활성 노드: ${nodeList.length}`);
  if (DURATION_MS) {
    const remaining = Math.max(0, (DURATION_MS - (Date.now() - startTime)) / 1000).toFixed(0);
    lines.push(`남은 시간: ${remaining}초`);
  }

  return lines.join('\n');
}

function buildJsonOutput() {
  const nodeList = [...nodes.values()].filter(n => n.nSubcarriers > 0);

  const result = {
    timestamp: new Date().toISOString(),
    elapsedMs: Date.now() - startTime,
    totalFrames,
    nodes: nodeList.map(node => {
      const cls = node.classify();
      return {
        nodeId: node.nodeId,
        address: node.address,
        channel: node.channel,
        freqMhz: node.freqMhz,
        rssi: node.rssi,
        noiseFloor: node.noiseFloor,
        fps: parseFloat(node.fps.toFixed(2)),
        nSubcarriers: node.nSubcarriers,
        frameCount: node.frameCount,
        classification: {
          nullCount: cls.nulls.length,
          dynamicCount: cls.dynamic.length,
          reflectorCount: cls.reflectors.length,
          staticCount: cls.walls.length,
          nullPercent: node.nSubcarriers > 0
            ? parseFloat(((cls.nulls.length / node.nSubcarriers) * 100).toFixed(1))
            : 0,
        },
        vitals: node.vitals ? {
          presence: node.vitals.presence,
          presenceScore: node.vitals.presenceScore,
          motionEnergy: node.vitals.motionEnergy,
          breathingRate: node.vitals.breathingRate,
          heartrate: node.vitals.heartrate,
          nPersons: node.vitals.nPersons,
          fall: node.vitals.fall,
        } : null,
        features: node.features ? node.features.features : null,
        amplitudes: Array.from(node.amplitudes.subarray(0, node.nSubcarriers)),
        phases: Array.from(node.phases.subarray(0, node.nSubcarriers)),
      };
    }),
    crossNode: computeCrossNodeCorrelation(),
  };

  return result;
}

function display() {
  if (JSON_OUTPUT) {
    const data = buildJsonOutput();
    process.stdout.write(JSON.stringify(data) + '\n');
  } else {
    // 화면을 지우고 커서를 상단으로 이동
    process.stdout.write('\x1B[2J\x1B[H');
    process.stdout.write(renderASCII() + '\n');
  }
}

// ---------------------------------------------------------------------------
// 메인 루프
// ---------------------------------------------------------------------------
function main() {
  const server = dgram.createSocket('udp4');

  server.on('error', (err) => {
    console.error(`UDP 에러: ${err.message}`);
    server.close();
    process.exit(1);
  });

  server.on('message', (msg, rinfo) => {
    handlePacket(msg, rinfo);
  });

  server.on('listening', () => {
    const addr = server.address();
    if (!JSON_OUTPUT) {
      console.log(`RuView RF 스캐너가 ${addr.address}:${addr.port}에서 수신 대기 중입니다.`);
      console.log('ESP32 노드로부터 CSI 프레임을 기다리는 중...\n');
    }
  });

  // Windows에서는 0.0.0.0 바인딩이 방화벽에 의해 차단될 수 있습니다.
  // --bind <ip> 옵션을 사용하여 WiFi IP를 명시하세요 (예: --bind 192.168.1.20)
  server.bind(PORT, args.bind);

  // 주기적인 화면 업데이트
  const displayTimer = setInterval(display, INTERVAL_MS);

  // 실행 시간 제한 처리
  if (DURATION_MS) {
    setTimeout(() => {
      clearInterval(displayTimer);

      if (JSON_OUTPUT) {
        // 최종 JSON 요약 출력
        const summary = buildJsonOutput();
        summary.final = true;
        process.stdout.write(JSON.stringify(summary) + '\n');
      } else {
        display();
        console.log('\n--- 스캔 완료 ---');

        const nodeList = [...nodes.values()].filter(n => n.nSubcarriers > 0);
        console.log(`실행 시간: ${(DURATION_MS / 1000).toFixed(0)}초`);
        console.log(`총 프레임: ${totalFrames}`);
        console.log(`감지된 노드 수: ${nodeList.length}`);

        for (const node of nodeList) {
          const cls = node.classify();
          console.log(`  노드 ${node.nodeId}: ${node.frameCount} 프레임, ${node.fps.toFixed(1)} fps, 채널 ${node.channel}, 음영 서브캐리어 ${cls.nulls.length}개 (${((cls.nulls.length / Math.max(1, node.nSubcarriers)) * 100).toFixed(0)}%)`);
        }
      }

      server.close();
      process.exit(0);
    }, DURATION_MS);
  }

  // 안전한 종료 처리
  process.on('SIGINT', () => {
    clearInterval(displayTimer);
    if (!JSON_OUTPUT) {
      console.log('\n종료 중...');
    }
    server.close();
    process.exit(0);
  });
}

main();
