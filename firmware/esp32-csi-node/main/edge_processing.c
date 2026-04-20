/**
 * @file edge_processing.c
 * @brief ADR-039 엣지 인텔리전스 — 듀얼 코어 CSI 처리 파이프라인.
 *
 * 코어 0 (WiFi 태스크): 원시 CSI 프레임을 잠금 없는(lock-free) SPSC 링 버퍼에 푸시합니다.
 * 코어 1 (DSP 태스크):  프레임을 팝(pop)하여 신호 처리 파이프라인을 실행합니다:
 *   1. I/Q 쌍으로부터 위상(Phase) 추출
 *   2. 위상 언래핑(Phase unwrapping, 연속 위상 확보)
 *   3. 서브캐리어별 Welford 분산 추적
 *   4. 분산 기준 상위 K개 서브캐리어(Top-K) 선택
 *   !5. Biquad IIR 대역 통과 필터 → 호흡(0.1-0.5 Hz), 심박수(0.8-2.0 Hz) 추출
 *   6. 제로 크로싱(Zero-crossing) 방식의 BPM 추정
 *   7. 존재 감지 (적응형 또는 고정 임계값)
 *   8. 낙상 감지 (위상 가속도 분석)
 *   9. 서브캐리어 그룹 클러스터링을 통한 다인원 생체 지표 측정
 *  10. 대역폭 감소를 위한 델타 압축 (XOR + RLE)
 *  11. 생체 지표 패킷 브로드캐스트 (매직 넘버 0xC5110002)
 */

#include "edge_processing.h"
#include "nvs_config.h"
#include "mmwave_sensor.h"

/* 런타임 설정 — main.c에 선언되어 있으며 부팅 시 NVS에서 로드됩니다. */
extern nvs_config_t g_nvs_config;
#include "wasm_runtime.h"
#include "stream_sender.h"

#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "sdkconfig.h"

static const char *TAG = "edge_proc";

/* ======================================================================
 * SPSC 링 버퍼 (잠금 없음, 단일 생산자 단일 소비자)
 * ====================================================================== */

static edge_ring_buf_t s_ring;
static uint32_t s_ring_drops;  /* 링 버퍼가 가득 차서 손실된 프레임 수. */

/* BPM 추정을 위한 스크래치 버퍼 — 스택 오버플로를 방지하기 위해 
 * 스택이 아닌 정적(static) 메모리로 이동했습니다. process_frame과 
 * update_multi_person_vitals를 합치면 8KB 태스크 스택 중 약 6.5-7.5KB를 
 * 사용했으나, 이를 통해 스택 공간 약 4KB를 절약했습니다. */
static float s_scratch_br[EDGE_PHASE_HISTORY_LEN];
static float s_scratch_hr[EDGE_PHASE_HISTORY_LEN];

static inline bool ring_push(const uint8_t *iq, uint16_t len,
                             int8_t rssi, uint8_t channel)
{
    uint32_t next = (s_ring.head + 1) % EDGE_RING_SLOTS;
    if (next == s_ring.tail) {
        s_ring_drops++;
        return false;  /* 버퍼 가득 참 — 프레임 버림. */
    }

    edge_ring_slot_t *slot = &s_ring.slots[s_ring.head];
    uint16_t copy_len = (len > EDGE_MAX_IQ_BYTES) ? EDGE_MAX_IQ_BYTES : len;
    memcpy(slot->iq_data, iq, copy_len);
    slot->iq_len = copy_len;
    slot->rssi = rssi;
    slot->channel = channel;
    slot->timestamp_us = (uint32_t)(esp_timer_get_time() & 0xFFFFFFFF);

    /* 메모리 배리어: head를 전진시키기 전에 슬롯 데이터가 먼저 기록되도록 보장합니다. */
    __sync_synchronize();
    s_ring.head = next;
    return true;
}

static inline bool ring_pop(edge_ring_slot_t *out)
{
    if (s_ring.tail == s_ring.head) {
        return false;  /* 비어 있음. */
    }

    memcpy(out, &s_ring.slots[s_ring.tail], sizeof(edge_ring_slot_t));

    __sync_synchronize();
    s_ring.tail = (s_ring.tail + 1) % EDGE_RING_SLOTS;
    return true;
}

/* ======================================================================
 * Biquad IIR 필터
 * ====================================================================== */

/**
 * 2차 버터워스 대역 통과(Butterworth bandpass) biquad 필터를 설계합니다.
 *
 * @param bq   출력 biquad 상태.
 * @param fs   샘플링 주파수 (Hz).
 * @param f_lo 하한 차단 주파수 (Hz).
 * @param f_hi 상한 차단 주파수 (Hz).
 */
static void biquad_bandpass_design(edge_biquad_t *bq, float fs,
                                   float f_lo, float f_hi)
{
    float w0 = 2.0f * M_PI * (f_lo + f_hi) / 2.0f / fs;
    float bw = 2.0f * M_PI * (f_hi - f_lo) / fs;
    float alpha = sinf(w0) * sinhf(logf(2.0f) / 2.0f * bw / sinf(w0));

    float a0_inv = 1.0f / (1.0f + alpha);
    bq->b0 =  alpha * a0_inv;
    bq->b1 =  0.0f;
    bq->b2 = -alpha * a0_inv;
    bq->a1 = -2.0f * cosf(w0) * a0_inv;
    bq->a2 =  (1.0f - alpha) * a0_inv;

    bq->x1 = bq->x2 = 0.0f;
    bq->y1 = bq->y2 = 0.0f;
}

static inline float biquad_process(edge_biquad_t *bq, float x)
{
    float y = bq->b0 * x + bq->b1 * bq->x1 + bq->b2 * bq->x2
            - bq->a1 * bq->y1 - bq->a2 * bq->y2;
    bq->x2 = bq->x1;
    bq->x1 = x;
    bq->y2 = bq->y1;
    bq->y1 = y;
    return y;
}

/* ======================================================================
 * 위상 추출 및 언래핑 (Unwrapping)
 * ====================================================================== */

/** 바이트 오프셋 위치의 I/Q 쌍으로부터 위상(라디안)을 추출합니다. */
static inline float extract_phase(const uint8_t *iq, uint16_t idx)
{
    int8_t i_val = (int8_t)iq[idx * 2];
    int8_t q_val = (int8_t)iq[idx * 2 + 1];
    return atan2f((float)q_val, (float)i_val);
}

/** 위상 연속성을 유지하기 위해 언래핑을 수행합니다 (2*pi 급변 방지). */
static inline float unwrap_phase(float prev, float curr)
{
    float diff = curr - prev;
    if (diff > M_PI)       diff -= 2.0f * M_PI;
    else if (diff < -M_PI) diff += 2.0f * M_PI;
    return prev + diff;
}

/* ======================================================================
 * Welford 순차 통계 (Running Statistics)
 * ====================================================================== */

static inline void welford_reset(edge_welford_t *w)
{
    w->mean = 0.0;
    w->m2   = 0.0;
    w->count = 0;
}

static inline void welford_update(edge_welford_t *w, double x)
{
    w->count++;
    double delta = x - w->mean;
    w->mean += delta / (double)w->count;
    double delta2 = x - w->mean;
    w->m2 += delta * delta2;
}

static inline double welford_variance(const edge_welford_t *w)
{
    return (w->count > 1) ? (w->m2 / (double)(w->count - 1)) : 0.0;
}

/* ======================================================================
 * 제로 크로싱(Zero-Crossing) BPM 추정
 * ====================================================================== */

/**
 * 양의 제로 크로싱을 사용하여 필터링된 신호로부터 BPM을 추정합니다.
 *
 * @param history     신호 버퍼 (필터링된 위상).
 * @param len         샘플 수.
 * @param sample_rate 샘플링 속도 (Hz).
 * @return 추정된 BPM, 크로싱이 부족한 경우 0.
 */
static float estimate_bpm_zero_crossing(const float *history, uint16_t len,
                                        float sample_rate)
{
    if (len < 4) return 0.0f;

    uint16_t crossings[128];
    uint16_t n_cross = 0;

    for (uint16_t i = 1; i < len && n_cross < 128; i++) {
        if (history[i - 1] <= 0.0f && history[i] > 0.0f) {
            crossings[n_cross++] = i;
        }
    }

    if (n_cross < 2) return 0.0f;

    /* 연속된 크로싱 간의 평균 주기 계산. */
    float total_period = 0.0f;
    for (uint16_t i = 1; i < n_cross; i++) {
        total_period += (float)(crossings[i] - crossings[i - 1]);
    }
    float avg_period_samples = total_period / (float)(n_cross - 1);

    if (avg_period_samples < 1.0f) return 0.0f;

    float freq_hz = sample_rate / avg_period_samples;
    return freq_hz * 60.0f;  /* Hz를 BPM으로 변환. */
}

/* ======================================================================
 * DSP 파이프라인 상태
 * ====================================================================== */

/** 엣지 처리 설정. */
static edge_config_t s_cfg;

/** 서브캐리어별 순차 분산 (Top-K 선택용). */
static edge_welford_t s_subcarrier_var[EDGE_MAX_SUBCARRIERS];

/** 서브캐리어별 이전 위상 (언래핑용). */
static float s_prev_phase[EDGE_MAX_SUBCARRIERS];
static bool  s_phase_initialized;

/** Top-K 서브캐리어 인덱스 (분산 내림차순 정렬). */
static uint8_t s_top_k[EDGE_TOP_K];
static uint8_t s_top_k_count;

/** 주 서브캐리어(최대 분산)의 위상 이력. */
static float s_phase_history[EDGE_PHASE_HISTORY_LEN];
static uint16_t s_history_len;
static uint16_t s_history_idx;

/** 호흡 및 심박수 측정을 위한 Biquad 필터. */
static edge_biquad_t s_bq_breathing;
static edge_biquad_t s_bq_heartrate;

/** BPM 추정을 위한 필터링된 신호 이력. */
static float s_breathing_filtered[EDGE_PHASE_HISTORY_LEN];
static float s_heartrate_filtered[EDGE_PHASE_HISTORY_LEN];

/** 최신 생체 지표 상태. */
static float    s_breathing_bpm;
static float    s_heartrate_bpm;
static float    s_motion_energy;
static float    s_presence_score;
static bool     s_presence_detected;
static bool     s_fall_detected;
static int8_t   s_latest_rssi;
static uint32_t s_frame_count;

/** 낙상 감지를 위한 이전 위상 속도 (가속도 계산용). */
static float s_prev_phase_velocity;

/** 낙상 감지 디바운스 상태 (issue #263). */
static uint8_t  s_fall_consec_count;   /**< 임계값을 초과한 연속 프레임 수. */
static int64_t  s_fall_last_alert_us;  /**< 마지막 낙상 경고 타임스탬프 (디바운스용). */

/** 적응형 캘리브레이션 상태. */
static bool     s_calibrated;
static float    s_calib_sum;
static float    s_calib_sum_sq;
static uint32_t s_calib_count;
static float    s_adaptive_threshold;

/** 마지막 생체 지표 전송 타임스탬프. */
static int64_t s_last_vitals_send_us;

/** 델타 압축 상태. */
static uint8_t s_prev_iq[EDGE_MAX_IQ_BYTES];
static uint16_t s_prev_iq_len;
static bool s_has_prev_iq;

/** ADR-069: 특징 벡터(Feature vector) 시퀀스 카운터. */
static uint16_t s_feature_seq;

/** 다인원 생체 지표 상태. */
static edge_person_vitals_t s_persons[EDGE_MAX_PERSONS];
static edge_biquad_t s_person_bq_br[EDGE_MAX_PERSONS];
static edge_biquad_t s_person_bq_hr[EDGE_MAX_PERSONS];
static float s_person_br_filt[EDGE_MAX_PERSONS][EDGE_PHASE_HISTORY_LEN];
static float s_person_hr_filt[EDGE_MAX_PERSONS][EDGE_PHASE_HISTORY_LEN];

/** 최신 생체 지표 패킷 (volatile 복사를 통해 스레드 안전성 확보). */
static volatile edge_vitals_pkt_t s_latest_pkt;
static volatile bool s_pkt_valid;

/* ======================================================================
 * Top-K 서브캐리어 선택
 * ====================================================================== */

/**
 * 분산이 큰 순서대로 상위 K개의 서브캐리어를 선택합니다.
 * 부분 삽입 정렬을 사용합니다 — n <= 128인 경우 O(n*K)로 충분히 빠릅니다.
 */
static void update_top_k(uint16_t n_subcarriers)
{
    uint8_t k = s_cfg.top_k_count;
    if (k > EDGE_TOP_K) k = EDGE_TOP_K;
    if (k > n_subcarriers) k = (uint8_t)n_subcarriers;

    /* 단순 선택 정렬: K개의 가장 큰 분산을 찾습니다. */
    bool used[EDGE_MAX_SUBCARRIERS];
    memset(used, 0, sizeof(used));

    for (uint8_t ki = 0; ki < k; ki++) {
        double best_var = -1.0;
        uint8_t best_idx = 0;

        for (uint16_t sc = 0; sc < n_subcarriers; sc++) {
            if (!used[sc]) {
                double v = welford_variance(&s_subcarrier_var[sc]);
                if (v > best_var) {
                    best_var = v;
                    best_idx = (uint8_t)sc;
                }
            }
        }

        s_top_k[ki] = best_idx;
        used[best_idx] = true;
    }

    s_top_k_count = k;
}

/* ======================================================================
 * 적응형 존재 감지 캘리브레이션
 * ====================================================================== */

static void calibration_update(float motion)
{
    if (s_calibrated) return;

    s_calib_sum += motion;
    s_calib_sum_sq += motion * motion;
    s_calib_count++;

    if (s_calib_count >= EDGE_CALIB_FRAMES) {
        float mean = s_calib_sum / (float)s_calib_count;
        float var = (s_calib_sum_sq / (float)s_calib_count) - (mean * mean);
        float sigma = (var > 0.0f) ? sqrtf(var) : 0.001f;

        s_adaptive_threshold = mean + EDGE_CALIB_SIGMA_MULT * sigma;
        if (s_adaptive_threshold < 0.01f) {
            s_adaptive_threshold = 0.01f;
        }

        s_calibrated = true;
        ESP_LOGI(TAG, "적응형 캘리브레이션 완료: mean=%.4f sigma=%.4f "
                 "threshold=%.4f (%lu 프레임 기준)",
                 mean, sigma, s_adaptive_threshold,
                 (unsigned long)s_calib_count);
    }
}

/* ======================================================================
 * 델타 압축 (XOR + RLE)
 * ====================================================================== */

/**
 * 이전 프레임 대비 I/Q 데이터를 델타 압축합니다.
 * 형식: [XOR된 바이트들], 이후 RLE 인코딩 수행.
 *
 * @param curr       현재 I/Q 데이터.
 * @param len        I/Q 데이터 길이.
 * @param out        출력 압축 버퍼.
 * @param out_max    최대 출력 버퍼 크기.
 * @return 압축된 크기, 압축이 오히려 데이터를 늘리는 경우 0 반환.
 */
static uint16_t delta_compress(const uint8_t *curr, uint16_t len,
                               uint8_t *out, uint16_t out_max)
{
    if (!s_has_prev_iq || len != s_prev_iq_len || len == 0) {
        return 0;
    }

    /* XOR 델타 계산. */
    uint8_t xor_buf[EDGE_MAX_IQ_BYTES];
    for (uint16_t i = 0; i < len; i++) {
        xor_buf[i] = curr[i] ^ s_prev_iq[i];
    }

    /* RLE 인코딩: [값, 횟수] 쌍으로 구성.
     * 횟수가 255를 초과하면 여러 쌍으로 나눕니다. */
    uint16_t out_idx = 0;

    uint16_t i = 0;
    while (i < len) {
        uint8_t val = xor_buf[i];
        uint16_t run = 1;
        while (i + run < len && xor_buf[i + run] == val && run < 255) {
            run++;
        }

        if (out_idx + 2 > out_max) return 0;  /* 오버플로 발생 시. */
        out[out_idx++] = val;
        out[out_idx++] = (uint8_t)run;
        i += run;
    }

    /* 실제로 공간이 절약되는 경우에만 압축 결과 사용. */
    if (out_idx >= len) {
        return 0;
    }

    return out_idx;
}

/**
 * 압축된 CSI 프레임을 전송합니다 (ADR-069를 위해 0xC5110003에서 0xC5110005로 재할당).
 *
 * 헤더:
 *   [0..3]   매직 넘버 0xC5110005 (LE)
 *   [4]      노드 ID
 *   [5]      채널
 *   [6..7]   원본 I/Q 길이 (LE u16)
 *   [8..9]   압축된 길이 (LE u16)
 *   [10..]   압축된 데이터
 */
static void send_compressed_frame(const uint8_t *iq_data, uint16_t iq_len,
                                  uint8_t channel)
{
    uint8_t comp_buf[EDGE_MAX_IQ_BYTES];
    uint16_t comp_len = delta_compress(iq_data, iq_len,
                                       comp_buf, sizeof(comp_buf));
    if (comp_len == 0) {
        /* 압축 효과가 없는 경우 전송을 건너뜁니다. */
        goto store_prev;
    }

    /* 압축 프레임 패킷 구성. */
    uint16_t pkt_size = 10 + comp_len;
    uint8_t pkt[10 + EDGE_MAX_IQ_BYTES];

    uint32_t magic = EDGE_COMPRESSED_MAGIC;
    memcpy(&pkt[0], &magic, 4);

    pkt[4] = g_nvs_config.node_id;
    pkt[5] = channel;
    memcpy(&pkt[6], &iq_len, 2);
    memcpy(&pkt[8], &comp_len, 2);
    memcpy(&pkt[10], comp_buf, comp_len);

    stream_sender_send(pkt, pkt_size);

    ESP_LOGD(TAG, "압축 프레임: %u → %u 바이트 (%.0f%% 감소)",
             iq_len, comp_len,
             (1.0f - (float)comp_len / (float)iq_len) * 100.0f);

store_prev:
    /* 현재 프레임을 다음 델타 계산을 위한 참조로 저장합니다. */
    memcpy(s_prev_iq, iq_data, iq_len);
    s_prev_iq_len = iq_len;
    s_has_prev_iq = true;
}

/* ======================================================================
 * 다인원 생체 지표 (Multi-Person Vitals)
 * ====================================================================== */

/**
 * 상위 K개 서브캐리어를 개인 그룹에 할당하여 다인원 생체 지표를 업데이트합니다.
 *
 * 할당 전략: 상위 K개 서브캐리어를 최대 EDGE_MAX_PERSONS 그룹에 고르게 나눕니다.
 * 각 그룹은 독립적인 위상 이력과 BPM 추정을 추적합니다.
 */
static void update_multi_person_vitals(const uint8_t *iq_data, uint16_t n_sc,
                                       float sample_rate)
{
    if (s_top_k_count < 2) return;

    /* 사용 가능한 서브캐리어를 기반으로 활성 인원수 결정. */
    uint8_t n_persons = s_top_k_count / 2;
    if (n_persons > EDGE_MAX_PERSONS) n_persons = EDGE_MAX_PERSONS;
    if (n_persons < 1) n_persons = 1;

    uint8_t subs_per_person = s_top_k_count / n_persons;

    for (uint8_t p = 0; p < n_persons; p++) {
        edge_person_vitals_t *pv = &s_persons[p];
        pv->active = true;
        pv->subcarrier_idx = s_top_k[p * subs_per_person];

        /* 해당 인원 그룹의 서브캐리어 평균 위상 계산. */
        float avg_phase = 0.0f;
        uint8_t count = 0;
        for (uint8_t s = 0; s < subs_per_person; s++) {
            uint8_t sc_idx = s_top_k[p * subs_per_person + s];
            if (sc_idx < n_sc) {
                avg_phase += extract_phase(iq_data, sc_idx);
                count++;
            }
        }
        if (count > 0) avg_phase /= (float)count;

        /* 언래핑 후 이력에 저장. */
        if (pv->history_len > 0) {
            uint16_t prev_idx = (pv->history_idx + EDGE_PHASE_HISTORY_LEN - 1)
                                % EDGE_PHASE_HISTORY_LEN;
            avg_phase = unwrap_phase(pv->phase_history[prev_idx], avg_phase);
        }

        pv->phase_history[pv->history_idx] = avg_phase;
        pv->history_idx = (pv->history_idx + 1) % EDGE_PHASE_HISTORY_LEN;
        if (pv->history_len < EDGE_PHASE_HISTORY_LEN) pv->history_len++;

        /* 필터링 및 BPM 추정. */
        float br_val = biquad_process(&s_person_bq_br[p], avg_phase);
        float hr_val = biquad_process(&s_person_bq_hr[p], avg_phase);

        uint16_t idx = (pv->history_idx + EDGE_PHASE_HISTORY_LEN - 1)
                       % EDGE_PHASE_HISTORY_LEN;
        s_person_br_filt[p][idx] = br_val;
        s_person_hr_filt[p][idx] = hr_val;

        /* 이력이 충분히 쌓인 경우 BPM 추정 수행. */
        if (pv->history_len >= 64) {
            /* 연속된 버퍼 구성 (스택 절약을 위해 정적 스크래치 버퍼 재사용). */
            uint16_t buf_len = pv->history_len;

            for (uint16_t i = 0; i < buf_len; i++) {
                uint16_t ri = (pv->history_idx + EDGE_PHASE_HISTORY_LEN
                               - buf_len + i) % EDGE_PHASE_HISTORY_LEN;
                s_scratch_br[i] = s_person_br_filt[p][ri];
                s_scratch_hr[i] = s_person_hr_filt[p][ri];
            }

            float br = estimate_bpm_zero_crossing(s_scratch_br, buf_len, sample_rate);
            float hr = estimate_bpm_zero_crossing(s_scratch_hr, buf_len, sample_rate);

            /* 타당성 범위 제한. */
            if (br >= 6.0f && br <= 40.0f) pv->breathing_bpm = br;
            if (hr >= 40.0f && hr <= 180.0f) pv->heartrate_bpm = hr;
        }
    }

    /* 나머지 인원은 비활성으로 표시. */
    for (uint8_t p = n_persons; p < EDGE_MAX_PERSONS; p++) {
        s_persons[p].active = false;
    }
}

/* ======================================================================
 * 생체 지표 패킷 전송
 * ====================================================================== */

static void send_vitals_packet(void)
{
    edge_vitals_pkt_t pkt;
    memset(&pkt, 0, sizeof(pkt));

    pkt.magic = EDGE_VITALS_MAGIC;
    pkt.node_id = g_nvs_config.node_id;

    pkt.flags = 0;
    if (s_presence_detected) pkt.flags |= 0x01;
    if (s_fall_detected)     pkt.flags |= 0x02;
    if (s_motion_energy > 0.01f) pkt.flags |= 0x04;

    pkt.breathing_rate = (uint16_t)(s_breathing_bpm * 100.0f);
    pkt.heartrate = (uint32_t)(s_heartrate_bpm * 10000.0f);
    pkt.rssi = s_latest_rssi;

    /* 활성 인원수 계산. */
    uint8_t n_active = 0;
    for (uint8_t p = 0; p < EDGE_MAX_PERSONS; p++) {
        if (s_persons[p].active) n_active++;
    }
    pkt.n_persons = n_active;

    pkt.motion_energy = s_motion_energy;
    pkt.presence_score = s_presence_score;
    pkt.timestamp_ms = (uint32_t)(esp_timer_get_time() / 1000);

    /* 스레드 안전 복사본 업데이트. */
    s_latest_pkt = pkt;
    s_pkt_valid = true;

    /* ADR-063: mmWave 센서가 활성화된 경우 48바이트 퓨전 패킷 전송. */
    mmwave_state_t mw;
    if (mmwave_sensor_get_state(&mw) && mw.detected) {
        edge_fused_vitals_pkt_t fpkt;
        memset(&fpkt, 0, sizeof(fpkt));

        fpkt.magic = EDGE_FUSED_MAGIC;
        fpkt.node_id = pkt.node_id;
        fpkt.flags = pkt.flags;
        if (mw.person_present) fpkt.flags |= 0x08;  /* Bit3 = mmwave 존재 감지 */
        fpkt.rssi = pkt.rssi;
        fpkt.n_persons = pkt.n_persons;
        fpkt.mmwave_type = (uint8_t)mw.type;
        fpkt.motion_energy = pkt.motion_energy;
        fpkt.presence_score = pkt.presence_score;
        fpkt.timestamp_ms = pkt.timestamp_ms;

        /* 칼만 필터 스타일 융합: mmWave를 우선하고 CSI를 보조로 사용. */
        if (mw.heart_rate_bpm > 0.0f && s_heartrate_bpm > 0.0f) {
            /* 가중 평균: mmWave 80%, CSI 20% (mmWave의 정확도가 더 높음). */
            float fused_hr = mw.heart_rate_bpm * 0.8f + s_heartrate_bpm * 0.2f;
            fpkt.heartrate = (uint32_t)(fused_hr * 10000.0f);
            fpkt.fusion_confidence = 90;
        } else if (mw.heart_rate_bpm > 0.0f) {
            fpkt.heartrate = (uint32_t)(mw.heart_rate_bpm * 10000.0f);
            fpkt.fusion_confidence = 85;
        } else {
            fpkt.heartrate = pkt.heartrate;
            fpkt.fusion_confidence = 50;
        }

        if (mw.breathing_rate > 0.0f && s_breathing_bpm > 0.0f) {
            float fused_br = mw.breathing_rate * 0.8f + s_breathing_bpm * 0.2f;
            fpkt.breathing_rate = (uint16_t)(fused_br * 100.0f);
        } else if (mw.breathing_rate > 0.0f) {
            fpkt.breathing_rate = (uint16_t)(mw.breathing_rate * 100.0f);
        } else {
            fpkt.breathing_rate = pkt.breathing_rate;
        }

        /* 서버 측 분석을 위한 원시 mmWave 값들. */
        fpkt.mmwave_hr_bpm = mw.heart_rate_bpm;
        fpkt.mmwave_br_bpm = mw.breathing_rate;
        fpkt.mmwave_distance = mw.distance_cm;
        fpkt.mmwave_targets = mw.target_count;
        fpkt.mmwave_confidence = (mw.frame_count > 10) ? 80 : 40;

        stream_sender_send((const uint8_t *)&fpkt, sizeof(fpkt));
    } else {
        /* mmWave 없음 — 표준 32바이트 패킷 전송. */
        stream_sender_send((const uint8_t *)&pkt, sizeof(pkt));
    }
}

/* ======================================================================
 * ADR-069: 특징 벡터(Feature Vector) 패킷 (48바이트, 생체 지표와 함께 1Hz 주기로 전송)
 * ====================================================================== */

static void send_feature_vector(void)
{
    edge_feature_pkt_t pkt;
    memset(&pkt, 0, sizeof(pkt));

    pkt.magic = EDGE_FEATURE_MAGIC;
    pkt.node_id = g_nvs_config.node_id;
    pkt.reserved = 0;
    pkt.seq = s_feature_seq++;
    pkt.timestamp_us = esp_timer_get_time();

    /* Dim 0: 존재 점수 (0.0-1.0, 원시 점수에서 정규화됨) */
    float p = s_presence_score;
    pkt.features[0] = p > 10.0f ? 1.0f : (p < 0.0f ? 0.0f : p / 10.0f);

    /* Dim 1: 움직임 에너지 (정규화됨, 0-1 범위) */
    float m = s_motion_energy;
    pkt.features[1] = m > 10.0f ? 1.0f : (m < 0.0f ? 0.0f : m / 10.0f);

    /* Dim 2: 호흡률 (BPM / 30, 0-1 범위) */
    pkt.features[2] = s_breathing_bpm > 0.0f
        ? (s_breathing_bpm / 30.0f > 1.0f ? 1.0f : s_breathing_bpm / 30.0f)
        : 0.0f;

    /* Dim 3: 심박수 (BPM / 120, 0-1 범위) */
    pkt.features[3] = s_heartrate_bpm > 0.0f
        ? (s_heartrate_bpm / 120.0f > 1.0f ? 1.0f : s_heartrate_bpm / 120.0f)
        : 0.0f;

    /* Dim 4: 위상 분산 평균 (상위 K개 서브캐리어) */
    float var_mean = 0.0f;
    if (s_top_k_count > 0) {
        float var_sum = 0.0f;
        uint8_t k = s_top_k_count < EDGE_TOP_K ? s_top_k_count : EDGE_TOP_K;
        for (uint8_t i = 0; i < k; i++) {
            var_sum += (float)welford_variance(&s_subcarrier_var[s_top_k[i]]);
        }
        var_mean = var_sum / (float)k;
    }
    pkt.features[4] = var_mean > 1.0f ? 1.0f : (var_mean < 0.0f ? 0.0f : var_mean);

    /* Dim 5: 인원수 (n_persons / 4, 0-1 범위) */
    uint8_t n_active = 0;
    for (uint8_t i = 0; i < EDGE_MAX_PERSONS; i++) {
        if (s_persons[i].active) n_active++;
    }
    pkt.features[5] = (float)n_active / 4.0f;
    if (pkt.features[5] > 1.0f) pkt.features[5] = 1.0f;

    /* Dim 6: 낙상 위험 (최근 감지 여부에 따라 0.0 또는 1.0) */
    pkt.features[6] = s_fall_detected ? 1.0f : 0.0f;

    /* Dim 7: RSSI 정규화 ((rssi + 100) / 100, 0-1 범위) */
    pkt.features[7] = ((float)s_latest_rssi + 100.0f) / 100.0f;
    if (pkt.features[7] > 1.0f) pkt.features[7] = 1.0f;
    if (pkt.features[7] < 0.0f) pkt.features[7] = 0.0f;

    stream_sender_send((const uint8_t *)&pkt, sizeof(pkt));
}

/* ======================================================================
 * 메인 DSP 파이프라인 (코어 1에서 실행됨)
 * ====================================================================== */

static void process_frame(const edge_ring_slot_t *slot)
{
    uint16_t n_subcarriers = slot->iq_len / 2;
    if (n_subcarriers == 0 || n_subcarriers > EDGE_MAX_SUBCARRIERS) return;

    s_frame_count++;
    s_latest_rssi = slot->rssi;

    /* 추정된 CSI 샘플링 속도 (일반적인 ESP32 CSI 기준 약 20 Hz). */
    const float sample_rate = 20.0f;

    /* --- 단계 1-2: 서브캐리어별 위상 추출 및 언래핑 --- */
    float phases[EDGE_MAX_SUBCARRIERS];
    for (uint16_t sc = 0; sc < n_subcarriers; sc++) {
        float raw_phase = extract_phase(slot->iq_data, sc);

        if (s_phase_initialized) {
            phases[sc] = unwrap_phase(s_prev_phase[sc], raw_phase);
        } else {
            phases[sc] = raw_phase;
        }
        s_prev_phase[sc] = phases[sc];
    }
    s_phase_initialized = true;

    /* --- 단계 3: 서브캐리어별 Welford 분산 업데이트 --- */
    for (uint16_t sc = 0; sc < n_subcarriers; sc++) {
        welford_update(&s_subcarrier_var[sc], (double)phases[sc]);
    }

    /* --- 단계 4: Top-K 선택 (비용 분산을 위해 100 프레임마다 수행) --- */
    if ((s_frame_count % 100) == 1 || s_top_k_count == 0) {
        update_top_k(n_subcarriers);
    }

    if (s_top_k_count == 0) return;

    /* --- 단계 5: 주 서브캐리어(최대 분산)의 위상 처리 --- */
    float primary_phase = phases[s_top_k[0]];

    /* 위상 이력 링 버퍼에 저장. */
    s_phase_history[s_history_idx] = primary_phase;
    s_history_idx = (s_history_idx + 1) % EDGE_PHASE_HISTORY_LEN;
    if (s_history_len < EDGE_PHASE_HISTORY_LEN) s_history_len++;

    /* --- 단계 6: Biquad 대역 통과 필터링 --- */
    float br_val = biquad_process(&s_bq_breathing, primary_phase);
    float hr_val = biquad_process(&s_bq_heartrate, primary_phase);

    uint16_t filt_idx = (s_history_idx + EDGE_PHASE_HISTORY_LEN - 1)
                        % EDGE_PHASE_HISTORY_LEN;
    s_breathing_filtered[filt_idx] = br_val;
    s_heartrate_filtered[filt_idx] = hr_val;

    /* --- 단계 7: BPM 추정 (제로 크로싱 방식) --- */
    if (s_history_len >= 64) {
        /* 링 버퍼로부터 연속된 버퍼 구성 (스택 공간 절약을 위해 정적 스크래치 버퍼 사용). */
        uint16_t buf_len = s_history_len;

        for (uint16_t i = 0; i < buf_len; i++) {
            uint16_t ri = (s_history_idx + EDGE_PHASE_HISTORY_LEN
                           - buf_len + i) % EDGE_PHASE_HISTORY_LEN;
            s_scratch_br[i] = s_breathing_filtered[ri];
            s_scratch_hr[i] = s_heartrate_filtered[ri];
        }

        float br_bpm = estimate_bpm_zero_crossing(s_scratch_br, buf_len, sample_rate);
        float hr_bpm = estimate_bpm_zero_crossing(s_scratch_hr, buf_len, sample_rate);

        /* 타당성 범위 제한: 호흡 6-40 BPM, 심박수 40-180 BPM. */
        if (br_bpm >= 6.0f && br_bpm <= 40.0f) s_breathing_bpm = br_bpm;
        if (hr_bpm >= 40.0f && hr_bpm <= 180.0f) s_heartrate_bpm = hr_bpm;
    }

    /* --- 단계 8: 움직임 에너지 계산 (최근 위상의 분산) --- */
    if (s_history_len >= 10) {
        float sum = 0.0f, sum2 = 0.0f;
        uint16_t window = (s_history_len < 20) ? s_history_len : 20;
        for (uint16_t i = 0; i < window; i++) {
            uint16_t ri = (s_history_idx + EDGE_PHASE_HISTORY_LEN
                           - window + i) % EDGE_PHASE_HISTORY_LEN;
            float v = s_phase_history[ri];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / (float)window;
        s_motion_energy = (sum2 / (float)window) - (mean * mean);
        if (s_motion_energy < 0.0f) s_motion_energy = 0.0f;
    }

    /* --- 단계 9: 존재 감지 --- */
    s_presence_score = s_motion_energy;

    /* 적응형 캘리브레이션: 첫 N 프레임으로부터 주변 노이즈 수준을 학습합니다. */
    if (!s_calibrated && s_cfg.presence_thresh == 0.0f) {
        calibration_update(s_motion_energy);
    }

    float threshold = s_cfg.presence_thresh;
    if (threshold == 0.0f && s_calibrated) {
        threshold = s_adaptive_threshold;
    } else if (threshold == 0.0f) {
        threshold = 0.05f;  /* 캘리브레이션 전까지 사용할 기본값. */
    }
    s_presence_detected = (s_presence_score > threshold);

    /* --- 단계 10: 낙상 감지 (위상 가속도 분석 + 디바운스, issue #263) --- */
    if (s_history_len >= 3) {
        uint16_t i0 = (s_history_idx + EDGE_PHASE_HISTORY_LEN - 1) % EDGE_PHASE_HISTORY_LEN;
        uint16_t i1 = (s_history_idx + EDGE_PHASE_HISTORY_LEN - 2) % EDGE_PHASE_HISTORY_LEN;
        float velocity = s_phase_history[i0] - s_phase_history[i1];
        float accel = fabsf(velocity - s_prev_phase_velocity);
        s_prev_phase_velocity = velocity;

        if (accel > s_cfg.fall_thresh) {
            s_fall_consec_count++;
        } else {
            s_fall_consec_count = 0;
        }

        /* EDGE_FALL_CONSEC_MIN 이상의 연속된 프레임이 임계값을 넘어야 하며,
         * 경고가 남발되지 않도록 쿨다운 기간을 둡니다. */
        int64_t now_us = esp_timer_get_time();
        int64_t cooldown_us = (int64_t)EDGE_FALL_COOLDOWN_MS * 1000;
        if (s_fall_consec_count >= EDGE_FALL_CONSEC_MIN
            && (now_us - s_fall_last_alert_us) >= cooldown_us)
        {
            s_fall_detected = true;
            s_fall_last_alert_us = now_us;
            s_fall_consec_count = 0;
            ESP_LOGW(TAG, "낙상 감지됨! accel=%.4f > thresh=%.4f (연속=%u)",
                     accel, s_cfg.fall_thresh, EDGE_FALL_CONSEC_MIN);
        } else if (s_fall_consec_count == 0) {
            s_fall_detected = false;
        }
    }

    /* --- 단계 11: 다인원 생체 지표 업데이트 --- */
    update_multi_person_vitals(slot->iq_data, n_subcarriers, sample_rate);

    /* --- 단계 12: 델타 압축 수행 --- */
    if (s_cfg.tier >= 2) {
        send_compressed_frame(slot->iq_data, slot->iq_len, slot->channel);
    }

    /* --- 단계 13: 설정된 주기에 따라 생체 지표 패킷 전송 --- */
    int64_t now_us = esp_timer_get_time();
    int64_t interval_us = (int64_t)s_cfg.vital_interval_ms * 1000;
    if ((now_us - s_last_vitals_send_us) >= interval_us) {
        send_vitals_packet();
        send_feature_vector();  /* ADR-069: 생체 지표와 동일한 1Hz 주기로 48바이트 특징 벡터 전송. */
        s_last_vitals_send_us = now_us;

        if ((s_frame_count % 200) == 0) {
            ESP_LOGI(TAG, "생체지표: br=%.1f hr=%.1f motion=%.4f pres=%s "
                     "fall=%s 인원=%u frames=%lu drops=%lu",
                     s_breathing_bpm, s_heartrate_bpm, s_motion_energy,
                     s_presence_detected ? "YES" : "no",
                     s_fall_detected ? "YES" : "no",
                     (unsigned)s_latest_pkt.n_persons,
                     (unsigned long)s_frame_count,
                     (unsigned long)s_ring_drops);
        }
    }

    /* --- 단계 14 (ADR-040): WASM 모듈로 데이터 전달 --- */
    if (s_cfg.tier >= 2 && s_pkt_valid) {
        /* WASM 호스트 API를 위해 I/Q로부터 진폭(Amplitudes) 추출. */
        float amplitudes[EDGE_MAX_SUBCARRIERS];
        for (uint16_t sc = 0; sc < n_subcarriers; sc++) {
            int8_t i_val = (int8_t)slot->iq_data[sc * 2];
            int8_t q_val = (int8_t)slot->iq_data[sc * 2 + 1];
            amplitudes[sc] = sqrtf((float)(i_val * i_val + q_val * q_val));
        }

        /* Welford 상태로부터 분산 배열 구성. */
        float variances[EDGE_MAX_SUBCARRIERS];
        for (uint16_t sc = 0; sc < n_subcarriers; sc++) {
            variances[sc] = (float)welford_variance(&s_subcarrier_var[sc]);
        }

        wasm_runtime_on_frame(phases, amplitudes, variances,
                              n_subcarriers,
                              (const edge_vitals_pkt_t *)&s_latest_pkt);
    }
}

/* ======================================================================
 * 엣지 처리 태스크 (코어 1에 고정)
 * ====================================================================== */

static void edge_task(void *arg)
{
    (void)arg;
    ESP_LOGI(TAG, "엣지 DSP 태스크가 코어 %d에서 시작됨 (tier=%u)",
             xPortGetCoreID(), s_cfg.tier);

    edge_ring_slot_t slot;

    /* 긴 지연(yield) 전에 처리할 최대 프레임 수. 붐비는 LAN(회사 네트워크, 
     * 수많은 AP) 환경에서는 링 버퍼가 계속 가득 찹니다. 배치 제한이 없으면 
     * 태스크가 프레임을 계속 처리하며 아주 짧은 지연(1-tick)만 가지게 되는데, 
     * 이는 높은 프레임률 상황에서 IDLE1 태스크를 굶게 만들어 5초 태스크 
     * 워치독을 트리거할 수 있습니다. #266, #321 참조. */

    while (1) {
        uint8_t processed = 0;

        while (processed < EDGE_BATCH_LIMIT && ring_pop(&slot)) {
            process_frame(&slot);
            processed++;
            /* 배치 내의 프레임 간에 1-tick 지연을 줍니다. */
            vTaskDelay(1);
        }

        if (processed > 0) {
            /* 배치 후 지연: 약 20ms 정도를 주어 지속적인 부하 상황에서도 
             * IDLE1이 실행되고 코어 1 워치독을 갱신할 수 있게 합니다. 
             * 틱 속도 독립성을 위해 pdMS_TO_TICKS를 사용합니다 (최소 1틱). */
            { TickType_t d = pdMS_TO_TICKS(20); vTaskDelay(d > 0 ? d : 1); }
        } else {
            /* 사용 가능한 프레임이 없는 경우 — 1틱 동안 대기합니다.
             * 참고: 100Hz 환경에서 pdMS_TO_TICKS(5)는 0이 되어 무한 루프를 돌 수 있습니다. */
            vTaskDelay(1);
        }
    }
}

/* ======================================================================
 * 공개 API
 * ====================================================================== */

bool edge_enqueue_csi(const uint8_t *iq_data, uint16_t iq_len,
                      int8_t rssi, uint8_t channel)
{
    return ring_push(iq_data, iq_len, rssi, channel);
}

bool edge_get_vitals(edge_vitals_pkt_t *pkt)
{
    if (!s_pkt_valid || pkt == NULL) return false;
    memcpy(pkt, (const void *)&s_latest_pkt, sizeof(edge_vitals_pkt_t));
    return true;
}

void edge_get_multi_person(edge_person_vitals_t *persons, uint8_t *n_active)
{
    uint8_t active = 0;
    for (uint8_t p = 0; p < EDGE_MAX_PERSONS; p++) {
        if (persons) persons[p] = s_persons[p];
        if (s_persons[p].active) active++;
    }
    if (n_active) *n_active = active;
}

void edge_get_phase_history(const float **out_buf, uint16_t *out_len,
                            uint16_t *out_idx)
{
    if (out_buf) *out_buf = s_phase_history;
    if (out_len) *out_len = s_history_len;
    if (out_idx) *out_idx = s_history_idx;
}

void edge_get_variances(float *out_variances, uint16_t n_subcarriers)
{
    if (out_variances == NULL) return;
    uint16_t n = (n_subcarriers > EDGE_MAX_SUBCARRIERS) ? EDGE_MAX_SUBCARRIERS : n_subcarriers;
    for (uint16_t i = 0; i < n; i++) {
        out_variances[i] = (float)welford_variance(&s_subcarrier_var[i]);
    }
}

esp_err_t edge_processing_init(const edge_config_t *cfg)
{
    if (cfg == NULL) {
        ESP_LOGE(TAG, "edge_processing_init: cfg가 NULL입니다.");
        return ESP_ERR_INVALID_ARG;
    }

    /* 설정 저장. */
    s_cfg = *cfg;

    ESP_LOGI(TAG, "엣지 처리 초기화 중 (tier=%u, top_k=%u, "
             "vital_interval=%ums, presence_thresh=%.3f)",
             s_cfg.tier, s_cfg.top_k_count,
             s_cfg.vital_interval_ms, s_cfg.presence_thresh);

    /* 모든 상태 초기화. */
    memset(&s_ring, 0, sizeof(s_ring));
    memset(s_subcarrier_var, 0, sizeof(s_subcarrier_var));
    memset(s_prev_phase, 0, sizeof(s_prev_phase));
    s_phase_initialized = false;
    s_top_k_count = 0;
    s_history_len = 0;
    s_history_idx = 0;
    s_breathing_bpm = 0.0f;
    s_heartrate_bpm = 0.0f;
    s_motion_energy = 0.0f;
    s_presence_score = 0.0f;
    s_presence_detected = false;
    s_fall_detected = false;
    s_latest_rssi = 0;
    s_frame_count = 0;
    s_prev_phase_velocity = 0.0f;
    s_fall_consec_count = 0;
    s_fall_last_alert_us = 0;
    s_last_vitals_send_us = 0;
    s_has_prev_iq = false;
    s_prev_iq_len = 0;
    s_pkt_valid = false;

    /* 캘리브레이션 상태 초기화. */
    s_calibrated = false;
    s_calib_sum = 0.0f;
    s_calib_sum_sq = 0.0f;
    s_calib_count = 0;
    s_adaptive_threshold = 0.05f;

    /* 다인원 상태 초기화. */
    memset(s_persons, 0, sizeof(s_persons));
    for (uint8_t p = 0; p < EDGE_MAX_PERSONS; p++) {
        s_persons[p].active = false;
    }

    /* Biquad 대역 통과 필터 설계.
     * 샘플링 속도 ~20 Hz (일반적인 ESP32 CSI 콜백 속도). */
    const float fs = 20.0f;
    biquad_bandpass_design(&s_bq_breathing, fs, 0.1f, 0.5f);
    biquad_bandpass_design(&s_bq_heartrate, fs, 0.8f, 2.0f);

    /* 개인별 필터 설계. */
    for (uint8_t p = 0; p < EDGE_MAX_PERSONS; p++) {
        biquad_bandpass_design(&s_person_bq_br[p], fs, 0.1f, 0.5f);
        biquad_bandpass_design(&s_person_bq_hr[p], fs, 0.8f, 2.0f);
    }

    if (s_cfg.tier == 0) {
        ESP_LOGI(TAG, "엣지 티어 0: 원시 데이터 패스스루 (DSP 태스크 없음)");
        return ESP_OK;
    }

    /* 코어 1에서 DSP 태스크 시작. */
    BaseType_t ret = xTaskCreatePinnedToCore(
        edge_task,
        "edge_dsp",
        8192,       /* 8 KB 스택 — DSP 파이프라인에 충분한 크기. */
        NULL,
        5,          /* 우선순위 5 — Idle보다 높고 WiFi보다 낮음. */
        NULL,
        1           /* 코어 1에 고정. */
    );

    if (ret != pdPASS) {
        ESP_LOGE(TAG, "엣지 DSP 태스크 생성 실패");
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(TAG, "코어 1에 엣지 DSP 태스크 생성됨 (stack=8192, priority=5)");
    return ESP_OK;
}
