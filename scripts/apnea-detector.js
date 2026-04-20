#!/usr/bin/env node
/**
 * ADR-077: 호흡 장애 선별 — 무호흡/저호흡 감지
 *
 * 호흡률 시계열을 모니터링하여 호흡 이벤트(10초 이상의 일시 정지)를 감지하고,
 * 사전 선별 검사를 위한 AHI(무호흡-저호흡 지수)를 계산합니다.
 *
 * 면책 조항: 이 도구는 사전 선별용이며 임상 진단 기기가 아닙니다.
 * 정확한 진단을 위해 전문의와 상담하고 수면다원검사(Polysomnography)를 받으십시오.
 *
 * 사용법:
 *   node scripts/apnea-detector.js --replay data/recordings/overnight-1775217646.csi.jsonl
 *   node scripts/apnea-detector.js --port 5006
 *   node scripts/apnea-detector.js --replay FILE --json
 *
 * ADR 문서: docs/adr/ADR-077-novel-rf-sensing-applications.md
 */

'use strict';

const dgram = require('dgram');
const fs = require('fs');
const readline = require('readline');
const { parseArgs } = require('util');

// ---------------------------------------------------------------------------
// CLI 설정
// ---------------------------------------------------------------------------
const { values: args } = parseArgs({
  options: {
    port:     { type: 'string', short: 'p', default: '5006' },
    replay:   { type: 'string', short: 'r' },
    json:     { type: 'boolean', default: false },
    interval: { type: 'string', short: 'i', default: '5000' },
    'apnea-threshold':   { type: 'string', default: '3.0' },
    'hypopnea-drop':     { type: 'string', default: '0.5' },
    'min-duration':      { type: 'string', default: '10' },
  },
  strict: true,
});

const PORT             = parseInt(args.port, 10);
const JSON_OUTPUT      = args.json;
const INTERVAL_MS      = parseInt(args.interval, 10);
const APNEA_THRESH     = parseFloat(args['apnea-threshold']);   // 이 호흡률 미만 = 무호흡
const HYPOPNEA_DROP    = parseFloat(args['hypopnea-drop']);     // 베이스라인 대비 50% 하락 = 저호흡
const MIN_DURATION_SEC = parseInt(args['min-duration'], 10);    // 이벤트 최소 지속 시간 (초)

// ---------------------------------------------------------------------------
// ADR-018 패킷 상수
// ---------------------------------------------------------------------------
const VITALS_MAGIC = 0xC5110002;
const FUSED_MAGIC  = 0xC5110004;

// ---------------------------------------------------------------------------
// 무호흡 감지 엔진
// ---------------------------------------------------------------------------
class ApneaDetector {
  constructor(opts) {
    this.apneaThresh = opts.apneaThresh;
    this.hypopneaDrop = opts.hypopneaDrop;
    this.minDurationSec = opts.minDurationSec;

    // 롤링 베이스라인 (지수 이동 평균, 5분 윈도우)
    this.baselineBR = null;
    this.baselineAlpha = 0.005; // 느린 적응 속도

    // 이벤트 추적
    this.events = [];           // { type, startTs, endTs, durationSec, avgBR }
    this.currentEvent = null;   // 진행 중인 이벤트
    this.eventSamples = [];     // 현재 이벤트 동안의 호흡률 샘플

    // 시간 추적
    this.startTime = null;
    this.lastTime = null;
    this.totalSamples = 0;

    // 시간당 추적
    this.hourlyEvents = new Map(); // hour_index -> count
  }

  ingest(timestamp, br) {
    if (!this.startTime) this.startTime = timestamp;
    this.lastTime = timestamp;
    this.totalSamples++;

    // 베이스라인 업데이트 ("정상적인" 호흡인 경우에만)
    if (br > this.apneaThresh * 2 && (!this.baselineBR || br < this.baselineBR * 2)) {
      if (this.baselineBR === null) {
        this.baselineBR = br;
      } else {
        this.baselineBR = this.baselineBR * (1 - this.baselineAlpha) + br * this.baselineAlpha;
      }
    }

    // 이벤트 감지
    const isApnea = br < this.apneaThresh;
    const isHypopnea = this.baselineBR && br < this.baselineBR * (1 - this.hypopneaDrop) && !isApnea;
    const inEvent = isApnea || isHypopnea;

    if (inEvent) {
      if (!this.currentEvent) {
        // 새로운 이벤트 시작
        this.currentEvent = {
          type: isApnea ? 'apnea' : 'hypopnea',
          startTs: timestamp,
        };
        this.eventSamples = [br];
      } else {
        this.eventSamples.push(br);
        // 호흡률이 더 떨어지면 저호흡을 무호흡으로 업그레이드
        if (isApnea && this.currentEvent.type === 'hypopnea') {
          this.currentEvent.type = 'apnea';
        }
      }
    } else {
      // 이벤트 종료
      if (this.currentEvent) {
        const duration = timestamp - this.currentEvent.startTs;
        if (duration >= this.minDurationSec) {
          const avgBR = this.eventSamples.reduce((a, b) => a + b, 0) / this.eventSamples.length;
          const event = {
            type: this.currentEvent.type,
            startTs: this.currentEvent.startTs,
            endTs: timestamp,
            durationSec: duration,
            avgBR,
          };
          this.events.push(event);

          // 시간별 추적
          const hourIdx = Math.floor((this.currentEvent.startTs - this.startTime) / 3600);
          this.hourlyEvents.set(hourIdx, (this.hourlyEvents.get(hourIdx) || 0) + 1);
        }
        this.currentEvent = null;
        this.eventSamples = [];
      }
    }

    return { isApnea, isHypopnea, baseline: this.baselineBR, br };
  }

  getAHI() {
    const hours = this.lastTime && this.startTime
      ? (this.lastTime - this.startTime) / 3600
      : 0;
    if (hours < 0.01) return { ahi: 0, hours, events: 0, severity: '데이터 부족' };

    const totalEvents = this.events.length;
    const ahi = totalEvents / hours;

    let severity;
    if (ahi < 5) severity = '정상 (Normal)';
    else if (ahi < 15) severity = '경증 (Mild)';
    else if (ahi < 30) severity = '중등도 (Moderate)';
    else severity = '중증 (Severe)';

    return { ahi, hours, events: totalEvents, severity };
  }

  getHourlyAHI() {
    const result = [];
    for (const [hour, count] of [...this.hourlyEvents.entries()].sort((a, b) => a[0] - b[0])) {
      result.push({ hour, events: count, ahi: count }); // 1시간당 이벤트 수
    }
    return result;
  }

  getEventSummary() {
    const apneas = this.events.filter(e => e.type === 'apnea');
    const hypopneas = this.events.filter(e => e.type === 'hypopnea');

    return {
      totalEvents: this.events.length,
      apneas: apneas.length,
      hypopneas: hypopneas.length,
      avgApneaDuration: apneas.length > 0
        ? apneas.reduce((s, e) => s + e.durationSec, 0) / apneas.length : 0,
      avgHypopneaDuration: hypopneas.length > 0
        ? hypopneas.reduce((s, e) => s + e.durationSec, 0) / hypopneas.length : 0,
      maxDuration: this.events.length > 0
        ? Math.max(...this.events.map(e => e.durationSec)) : 0,
      baselineBR: this.baselineBR || 0,
    };
  }
}

// ---------------------------------------------------------------------------
// 패킷 파싱
// ---------------------------------------------------------------------------
function parseVitalsJsonl(record) {
  if (record.type !== 'vitals') return null;
  return { timestamp: record.timestamp, nodeId: record.node_id, br: record.breathing_bpm || 0 };
}

function parseVitalsUdp(buf) {
  if (buf.length < 32) return null;
  const magic = buf.readUInt32LE(0);
  if (magic !== VITALS_MAGIC && magic !== FUSED_MAGIC) return null;
  return {
    timestamp: Date.now() / 1000,
    nodeId: buf.readUInt8(4),
    br: buf.readUInt16LE(6) / 100,
  };
}

// ---------------------------------------------------------------------------
// 리플레이(Replay) 모드
// ---------------------------------------------------------------------------
async function startReplay(filePath) {
  if (!fs.existsSync(filePath)) {
    console.error(`파일을 찾을 수 없습니다: ${filePath}`);
    process.exit(1);
  }

  const detector = new ApneaDetector({
    apneaThresh: APNEA_THRESH,
    hypopneaDrop: HYPOPNEA_DROP,
    minDurationSec: MIN_DURATION_SEC,
  });

  const rl = readline.createInterface({
    input: fs.createReadStream(filePath),
    crlfDelay: Infinity,
  });

  let vitalsCount = 0;
  let lastPrintTs = 0;

  for await (const line of rl) {
    if (!line.trim()) continue;
    let record;
    try { record = JSON.parse(line); } catch { continue; }

    const v = parseVitalsJsonl(record);
    if (!v) continue;

    const state = detector.ingest(v.timestamp, v.br);
    vitalsCount++;

    // 새로운 이벤트 즉시 출력
    const lastEvent = detector.events.length > 0 ? detector.events[detector.events.length - 1] : null;
    if (lastEvent && lastEvent.endTs === v.timestamp) {
      if (JSON_OUTPUT) {
        console.log(JSON.stringify({
          type: 'event',
          event_type: lastEvent.type,
          start: lastEvent.startTs,
          end: lastEvent.endTs,
          duration_sec: +lastEvent.durationSec.toFixed(1),
          avg_br: +lastEvent.avgBR.toFixed(2),
        }));
      } else {
        const ts = new Date(lastEvent.startTs * 1000).toISOString().slice(11, 19);
        const tag = lastEvent.type === 'apnea' ? '!! 무호흡(APNEA)  ' : '~  저호흡(HYPOPNEA)';
        console.log(`[${ts}] ${tag} | 지속시간 ${lastEvent.durationSec.toFixed(1)}초 | 평균 호흡률 ${lastEvent.avgBR.toFixed(1)} BPM`);
      }
    }

    // 주기적인 상태 출력
    const tsMs = v.timestamp * 1000;
    if (tsMs - lastPrintTs >= INTERVAL_MS * 2) {
      if (!JSON_OUTPUT) {
        const ahi = detector.getAHI();
        const ts = new Date(v.timestamp * 1000).toISOString().slice(11, 19);
        console.log(`[${ts}] 호흡률 ${v.br.toFixed(1)} | 베이스라인 ${(state.baseline || 0).toFixed(1)} | AHI ${ahi.ahi.toFixed(1)} (${ahi.severity}) | 이벤트 ${ahi.events}회 / ${ahi.hours.toFixed(2)}시간`);
      }
      lastPrintTs = tsMs;
    }
  }

  // 최종 요약
  const ahi = detector.getAHI();
  const summary = detector.getEventSummary();

  if (JSON_OUTPUT) {
    console.log(JSON.stringify({
      type: 'summary',
      ahi: +ahi.ahi.toFixed(2),
      severity: ahi.severity,
      hours: +ahi.hours.toFixed(3),
      ...summary,
      hourly: detector.getHourlyAHI(),
    }));
  } else {
    console.log('\n' + '='.repeat(60));
    console.log('무호흡 선별 검사 요약 (APNEA SCREENING SUMMARY)');
    console.log('면책 조항: 사전 선별용입니다. 전문의와 상담하십시오.');
    console.log('='.repeat(60));
    console.log(`모니터링 시간:     ${ahi.hours.toFixed(2)} 시간 (${vitalsCount} 샘플)`);
    console.log(`AHI 지수:          시간당 ${ahi.ahi.toFixed(1)} 회 이벤트`);
    console.log(`심각도:            ${ahi.severity}`);
    console.log(`총 이벤트:         ${summary.totalEvents} 회`);
    console.log(`  무호흡:          ${summary.apneas} 회 (평균 ${summary.avgApneaDuration.toFixed(1)}초)`);
    console.log(`  저호흡:          ${summary.hypopneas} 회 (평균 ${summary.avgHypopneaDuration.toFixed(1)}초)`);
    console.log(`  최장 이벤트:     ${summary.maxDuration.toFixed(1)}초`);
    console.log(`평균 베이스라인:   ${summary.baselineBR.toFixed(1)} BPM`);

    const hourly = detector.getHourlyAHI();
    if (hourly.length > 0) {
      console.log('\n시간별 상세 내역:');
      for (const h of hourly) {
        const bar = '\u2588'.repeat(Math.min(h.events, 40));
        console.log(`  ${h.hour}시간째: ${bar} ${h.events} 회 이벤트 (AHI ${h.ahi})`);
      }
    }

    // 이벤트 타임라인
    if (detector.events.length > 0 && detector.events.length <= 50) {
      console.log('\n이벤트 타임라인:');
      for (const e of detector.events) {
        const ts = new Date(e.startTs * 1000).toISOString().slice(11, 19);
        const tag = e.type === 'apnea' ? '무호흡  ' : '저호흡  ';
        console.log(`  [${ts}] ${tag} ${e.durationSec.toFixed(1)}초 (평균 호흡률 ${e.avgBR.toFixed(1)})`);
      }
    } else if (detector.events.length > 50) {
      console.log(`\n(총 ${detector.events.length}개 이벤트 중 처음/마지막 5개 표시)`);
      for (const e of detector.events.slice(0, 5)) {
        const ts = new Date(e.startTs * 1000).toISOString().slice(11, 19);
        console.log(`  [${ts}] ${e.type.padEnd(8)} ${e.durationSec.toFixed(1)}초`);
      }
      console.log('  ...');
      for (const e of detector.events.slice(-5)) {
        const ts = new Date(e.startTs * 1000).toISOString().slice(11, 19);
        console.log(`  [${ts}] ${e.type.padEnd(8)} ${e.durationSec.toFixed(1)}초`);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 라이브 UDP 모드
// ---------------------------------------------------------------------------
function startLive() {
  const detector = new ApneaDetector({
    apneaThresh: APNEA_THRESH,
    hypopneaDrop: HYPOPNEA_DROP,
    minDurationSec: MIN_DURATION_SEC,
  });

  const server = dgram.createSocket('udp4');

  server.on('message', (buf) => {
    const v = parseVitalsUdp(buf);
    if (!v) return;

    const state = detector.ingest(v.timestamp, v.br);

    // 새로운 이벤트 알림
    const lastEvent = detector.events.length > 0 ? detector.events[detector.events.length - 1] : null;
    if (lastEvent && Math.abs(lastEvent.endTs - v.timestamp) < 2) {
      if (JSON_OUTPUT) {
        console.log(JSON.stringify({
          type: 'event', event_type: lastEvent.type,
          duration_sec: +lastEvent.durationSec.toFixed(1),
          avg_br: +lastEvent.avgBR.toFixed(2),
        }));
      } else {
        const tag = lastEvent.type === 'apnea' ? '!! 무호흡(APNEA)' : '~  저호흡(HYPOPNEA)';
        console.log(`${tag} | 지속시간 ${lastEvent.durationSec.toFixed(1)}초 | 평균 호흡률 ${lastEvent.avgBR.toFixed(1)}`);
      }
    }
  });

  setInterval(() => {
    if (!JSON_OUTPUT) {
      const ahi = detector.getAHI();
      process.stdout.write('\x1B[2J\x1B[H');
      console.log('=== 무호흡 선별 검사기 (ADR-077) ===');
      console.log('면책 조항: 사전 선별용입니다. 진단 기기가 아닙니다.');
      console.log('');
      console.log(`AHI 지수: 시간당 ${ahi.ahi.toFixed(1)} 회 | 심각도: ${ahi.severity}`);
      console.log(`이벤트: ${ahi.hours.toFixed(2)} 시간 동안 총 ${ahi.events} 회 발생`);
      console.log(`베이스라인 호흡률: ${(detector.baselineBR || 0).toFixed(1)} BPM`);

      if (detector.events.length > 0) {
        console.log('\n최근 이벤트:');
        for (const e of detector.events.slice(-5)) {
          const ts = new Date(e.startTs * 1000).toISOString().slice(11, 19);
          console.log(`  [${ts}] ${e.type.padEnd(8)} ${e.durationSec.toFixed(1)}초 (BPM ${e.avgBR.toFixed(1)})`);
        }
      }
    }
  }, INTERVAL_MS);

  server.bind(PORT, () => {
    if (!JSON_OUTPUT) {
      console.log(`무호흡 감지기가 UDP :${PORT}에서 수신 대기 중입니다.`);
      console.log('면책 조항: 사전 선별용입니다. 전문의와 상담하십시오.\n');
    }
  });

  process.on('SIGINT', () => {
    const ahi = detector.getAHI();
    if (!JSON_OUTPUT) {
      console.log(`\n세션 요약 - AHI: ${ahi.ahi.toFixed(1)} (${ahi.severity}) | 이벤트 ${ahi.events}회 / ${ahi.hours.toFixed(2)}시간`);
    }
    server.close();
    process.exit(0);
  });
}

// ---------------------------------------------------------------------------
// 진입점
// ---------------------------------------------------------------------------
if (args.replay) {
  startReplay(args.replay);
} else {
  startLive();
}
