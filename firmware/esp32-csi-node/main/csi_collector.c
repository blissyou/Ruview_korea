/**
 * @file csi_collector.c
 * @brief CSI 데이터 수집 및 ADR-018 바이너리 프레임 직렬화.
 *
 * ESP-IDF WiFi CSI 콜백을 등록하고 들어오는 CSI 데이터를
 * UDP 전송을 위한 ADR-018 바이너리 프레임 형식으로 직렬화합니다.
 *
 * ADR-029 확장 기능:
 *   - 다중 대역 센싱을 위한 채널 호핑 테이블 (기본값: 채널 1/6/11)
 *   - 설정 가능한 체류 시간(dwell interval)에 따른 타이머 기반 채널 호핑
 *   - 센싱 전용 TX를 위한 NDP(Null Data Packet) 프레임 주입 스텁
 */

#include "csi_collector.h"
#include "nvs_config.h"
#include "stream_sender.h"
#include "edge_processing.h"

#include <string.h>
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_timer.h"
#include "sdkconfig.h"

/* ADR-060: MAC 필터 및 채널 오버라이드를 위해 전역 NVS 설정에 접근합니다. */
extern nvs_config_t g_nvs_config;

/* ADR-057: 빌드 타임 가드 — sdkconfig에서 CSI가 활성화되지 않은 경우 조기에 실패 처리합니다.
 * 이 가드가 없으면 펌웨어가 컴파일은 되지만 실행 시점에 다음과 같은 메시지와 함께 충돌합니다:
 *   "E (xxxx) wifi:CSI not enabled in menuconfig!"
 * 이는 사전 빌드된 바이너리를 사용하는 사용자에게 혼란을 줄 수 있습니다. */
#ifndef CONFIG_ESP_WIFI_CSI_ENABLED
#error "CONFIG_ESP_WIFI_CSI_ENABLED가 sdkconfig에 설정되어야 합니다. " \
       "방법: idf.py menuconfig -> Component config -> Wi-Fi -> Enable WiFi CSI를 실행하거나, " \
       "빌드 전에 sdkconfig.defaults.template을 sdkconfig.defaults로 복사하세요."
#endif

static const char *TAG = "csi_collector";

static uint32_t s_sequence = 0;
static uint32_t s_cb_count = 0;
static uint32_t s_send_ok = 0;
static uint32_t s_send_fail = 0;
static uint32_t s_rate_skip = 0;

/**
 * UDP 전송 간의 최소 간격 (마이크로초 단위).
 * 난잡한(promiscuous) 모드에서 CSI 콜백은 초당 수백 번 발생할 수 있습니다.
 * lwIP 패킷 버퍼 고갈(ENOMEM)을 방지하기 위해 전송 속도를 제한합니다.
 * 기본값: 20ms = 최대 50Hz 전송 속도.
 */
#define CSI_MIN_SEND_INTERVAL_US  (20 * 1000)
static int64_t s_last_send_us = 0;

/* ---- ADR-029: 채널 호핑 상태 ---- */

/** 채널 호핑 테이블 (부팅 시 NVS에서 로드되거나 set_hop_table을 통해 채워짐). */
static uint8_t  s_hop_channels[CSI_HOP_CHANNELS_MAX] = {1, 6, 11, 36, 40, 44};

/** 호핑 테이블의 활성 채널 수. 1이면 단일 채널 모드(호핑 없음)입니다. */
static uint8_t  s_hop_count   = 1;

/** 채널당 체류 시간 (밀리초 단위). */
static uint32_t s_dwell_ms    = 50;

/** s_hop_channels의 현재 인덱스. */
static uint8_t  s_hop_index   = 0;

/** 주기적 호핑 타이머 핸들. 타이머가 실행 중이지 않을 때는 NULL입니다. */
static esp_timer_handle_t s_hop_timer = NULL;

/**
 * CSI 데이터를 ADR-018 바이너리 프레임 형식으로 직렬화합니다.
 *
 * 레이아웃:
 *   [0..3]   매직 넘버: 0xC5110001 (LE)
 *   [4]      노드 ID
 *   [5]      안테나 수 (rx_ctrl.rx_ant + 1 가능하면 사용, 아니면 1)
 *   [6..7]   서브캐리어 수 (LE u16) = len / (2 * 안테나 수)
 *   [8..11]  주파수 MHz (LE u32) — 채널에서 유도됨
 *   [12..15] 시퀀스 번호 (LE u32)
 *   [16]     RSSI (i8)
 *   [17]     노이즈 플로어 (i8)
 *   [18..19] 예약됨
 *   [20..]   I/Q 데이터 (ESP-IDF 콜백에서 받은 원시 바이트)
 */
size_t csi_serialize_frame(const wifi_csi_info_t *info, uint8_t *buf, size_t buf_len)
{
    if (info == NULL || buf == NULL || info->buf == NULL) {
        return 0;
    }

    uint8_t n_antennas = 1;  /* ESP32-S3는 일반적으로 CSI에 대해 1개의 안테나를 보고함 */
    uint16_t iq_len = (uint16_t)info->len;
    uint16_t n_subcarriers = iq_len / (2 * n_antennas);

    size_t frame_size = CSI_HEADER_SIZE + iq_len;
    if (frame_size > buf_len) {
        ESP_LOGW(TAG, "버퍼가 너무 작음: 필요 %u, 보유 %u", (unsigned)frame_size, (unsigned)buf_len);
        return 0;
    }

    /* 채널 번호에서 주파수 계산 */
    uint8_t channel = info->rx_ctrl.channel;
    uint32_t freq_mhz;
    if (channel >= 1 && channel <= 13) {
        freq_mhz = 2412 + (channel - 1) * 5;
    } else if (channel == 14) {
        freq_mhz = 2484;
    } else if (channel >= 36 && channel <= 177) {
        freq_mhz = 5000 + channel * 5;
    } else {
        freq_mhz = 0;
    }

    /* 매직 넘버 (LE) */
    uint32_t magic = CSI_MAGIC;
    memcpy(&buf[0], &magic, 4);

    /* 노드 ID (컴파일 타임 Kconfig이 아닌 NVS 런타임 설정에서 가져옴) */
    buf[4] = g_nvs_config.node_id;

    /* 안테나 수 */
    buf[5] = n_antennas;

    /* 서브캐리어 수 (LE u16) */
    memcpy(&buf[6], &n_subcarriers, 2);

    /* 주파수 MHz (LE u32) */
    memcpy(&buf[8], &freq_mhz, 4);

    /* 시퀀스 번호 (LE u32) */
    uint32_t seq = s_sequence++;
    memcpy(&buf[12], &seq, 4);

    /* RSSI (i8) */
    buf[16] = (uint8_t)(int8_t)info->rx_ctrl.rssi;

    /* 노이즈 플로어 (i8) */
    buf[17] = (uint8_t)(int8_t)info->rx_ctrl.noise_floor;

    /* 예약됨 */
    buf[18] = 0;
    buf[19] = 0;

    /* I/Q 데이터 */
    memcpy(&buf[CSI_HEADER_SIZE], info->buf, iq_len);

    return frame_size;
}

/**
 * WiFi CSI 콜백 — CSI 데이터가 사용 가능할 때 ESP-IDF에 의해 호출됩니다.
 */
static void wifi_csi_callback(void *ctx, wifi_csi_info_t *info)
{
    (void)ctx;

    /* ADR-060: MAC 주소 필터링 — 일치하지 않는 소스의 프레임은 버립니다. */
    if (g_nvs_config.filter_mac_set) {
        if (memcmp(info->mac, g_nvs_config.filter_mac, 6) != 0) {
            return;  /* 소스 MAC이 필터와 일치하지 않음 — 프레임 건너뜀. */
        }
    }

    s_cb_count++;

    if (s_cb_count <= 3 || (s_cb_count % 100) == 0) {
        ESP_LOGI(TAG, "CSI 콜백 #%lu: len=%d rssi=%d ch=%d",
                 (unsigned long)s_cb_count, info->len,
                 info->rx_ctrl.rssi, info->rx_ctrl.channel);
    }

    uint8_t frame_buf[CSI_MAX_FRAME_SIZE];
    size_t frame_len = csi_serialize_frame(info, frame_buf, sizeof(frame_buf));

    if (frame_len > 0) {
        /* lwIP pbuf 고갈로 인한 ENOMEM을 방지하기 위해 UDP 전송 속도를 제한합니다.
         * promiscuous 모드에서 CSI 콜백은 초당 100~500회 이상 발생할 수 있습니다.
         * 센싱 파이프라인에는 20~50Hz만 필요합니다. */
        int64_t now = esp_timer_get_time();
        if ((now - s_last_send_us) >= CSI_MIN_SEND_INTERVAL_US) {
            int ret = stream_sender_send(frame_buf, frame_len);
            if (ret > 0) {
                s_send_ok++;
                s_last_send_us = now;
            } else {
                s_send_fail++;
                if (s_send_fail <= 5) {
                    ESP_LOGW(TAG, "sendto 실패 (누적 실패 #%lu)", (unsigned long)s_send_fail);
                }
            }
        } else {
            s_rate_skip++;
        }
    }

    /* ADR-039: 원시 I/Q 데이터를 엣지 처리 링 버퍼에 추가합니다. */
    if (info->buf && info->len > 0) {
        edge_enqueue_csi((const uint8_t *)info->buf, (uint16_t)info->len,
                         (int8_t)info->rx_ctrl.rssi, info->rx_ctrl.channel);
    }
}

/**
 * promiscuous 모드 콜백 — 수신된 모든 프레임에서 CSI가 발생하도록 설정하는 데 필요합니다.
 * 패킷 내용 자체는 필요하지 않고, 수신에 의해 트리거되는 CSI만 필요합니다.
 */
static void wifi_promiscuous_cb(void *buf, wifi_promiscuous_pkt_type_t type)
{
    /* 아무 작업도 하지 않음: CSI 콜백은 별도로 등록되어 병렬로 실행됩니다. */
    (void)buf;
    (void)type;
}

void csi_collector_init(void)
{
    /* ADR-060: CSI 채널 결정.
     * 우선순위: 1) NVS 오버라이드 (--channel), 2) 연결된 AP 채널, 3) Kconfig 기본값. */
    uint8_t csi_channel = (uint8_t)CONFIG_CSI_WIFI_CHANNEL;

    if (g_nvs_config.csi_channel > 0) {
        /* provision.py --channel을 통한 명시적 NVS 오버라이드 */
        csi_channel = g_nvs_config.csi_channel;
        ESP_LOGI(TAG, "NVS 채널 오버라이드 사용: %u", (unsigned)csi_channel);
    } else {
        /* 연결된 AP에서 자동 감지 */
        wifi_ap_record_t ap_info;
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK && ap_info.primary > 0) {
            csi_channel = ap_info.primary;
            ESP_LOGI(TAG, "AP 채널 자동 감지됨: %u", (unsigned)csi_channel);
        } else {
            ESP_LOGW(TAG, "AP 채널을 감지할 수 없어 Kconfig 기본값 사용: %u",
                     (unsigned)csi_channel);
        }
    }

    /* 호핑 테이블의 첫 번째 채널을 일치하도록 업데이트합니다. */
    s_hop_channels[0] = csi_channel;

    /* promiscuous 모드 활성화 — 안정적인 CSI 콜백을 위해 필요합니다.
     * 이 설정이 없으면 CSI는 이 스테이션으로 향하는 프레임에 대해서만 발생하며,
     * 조용한 네트워크에서는 발생 빈도가 매우 낮을 수 있습니다. */
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(wifi_promiscuous_cb));

    wifi_promiscuous_filter_t filt = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA,
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));

    ESP_LOGI(TAG, "CSI 캡처를 위한 Promiscuous 모드 활성화됨");

    wifi_csi_config_t csi_config = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = true,
        .ltf_merge_en = true,
        .channel_filter_en = false,
        .manu_scale = false,
        .shift = false,
    };

    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    if (g_nvs_config.filter_mac_set) {
        ESP_LOGI(TAG, "MAC 필터 활성: %02x:%02x:%02x:%02x:%02x:%02x",
                 g_nvs_config.filter_mac[0], g_nvs_config.filter_mac[1],
                 g_nvs_config.filter_mac[2], g_nvs_config.filter_mac[3],
                 g_nvs_config.filter_mac[4], g_nvs_config.filter_mac[5]);
    }

    ESP_LOGI(TAG, "CSI 수집 초기화됨 (node_id=%d, channel=%u)",
             g_nvs_config.node_id, (unsigned)csi_channel);
}

/* ---- ADR-029: 채널 호핑 ---- */

void csi_collector_set_hop_table(const uint8_t *channels, uint8_t hop_count, uint32_t dwell_ms)
{
    if (channels == NULL) {
        ESP_LOGW(TAG, "csi_collector_set_hop_table: channels가 NULL입니다.");
        return;
    }
    if (hop_count == 0 || hop_count > CSI_HOP_CHANNELS_MAX) {
        ESP_LOGW(TAG, "csi_collector_set_hop_table: 유효하지 않은 hop_count=%u (최대=%u)",
                 (unsigned)hop_count, (unsigned)CSI_HOP_CHANNELS_MAX);
        return;
    }
    if (dwell_ms < 10) {
        ESP_LOGW(TAG, "csi_collector_set_hop_table: dwell_ms=%lu가 너무 작아 10으로 제한합니다.",
                 (unsigned long)dwell_ms);
        dwell_ms = 10;
    }

    memcpy(s_hop_channels, channels, hop_count);
    s_hop_count = hop_count;
    s_dwell_ms  = dwell_ms;
    s_hop_index = 0;

    ESP_LOGI(TAG, "호핑 테이블 설정됨: %u 채널, 체류시간=%lu ms", (unsigned)hop_count,
             (unsigned long)dwell_ms);
    for (uint8_t i = 0; i < hop_count; i++) {
        ESP_LOGI(TAG, "  hop[%u] = channel %u", (unsigned)i, (unsigned)channels[i]);
    }
}

void csi_hop_next_channel(void)
{
    if (s_hop_count <= 1) {
        /* 단일 채널 모드: 하위 호환성을 위해 아무 작업도 하지 않음. */
        return;
    }

    s_hop_index = (s_hop_index + 1) % s_hop_count;
    uint8_t channel = s_hop_channels[s_hop_index];

    /*
     * esp_wifi_set_channel()은 기본 채널을 변경합니다.
     * 두 번째 매개변수는 HT40용 보조 채널 오프셋입니다.
     * 센싱을 위해 HT20(보조 채널 없음)을 사용합니다.
     */
    esp_err_t err = esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "%u 채널로의 호핑 실패: %s", (unsigned)channel, esp_err_to_name(err));
    } else if ((s_cb_count % 200) == 0) {
        /* 호핑이 작동 중임을 확인하기 위한 주기적 로그 (매번 기록하지 않음). */
        ESP_LOGI(TAG, "%u 채널로 호핑됨 (인덱스 %u/%u)",
                 (unsigned)channel, (unsigned)s_hop_index, (unsigned)s_hop_count);
    }
}

/**
 * 채널 호핑용 타이머 콜백.
 * esp_timer 컨텍스트에서 s_dwell_ms 밀리초마다 호출됩니다.
 */
static void hop_timer_cb(void *arg)
{
    (void)arg;
    csi_hop_next_channel();
}

void csi_collector_start_hop_timer(void)
{
    if (s_hop_count <= 1) {
        ESP_LOGI(TAG, "단일 채널 모드: 호핑 타이머를 시작하지 않음");
        return;
    }

    if (s_hop_timer != NULL) {
        ESP_LOGW(TAG, "호핑 타이머가 이미 실행 중임");
        return;
    }

    esp_timer_create_args_t timer_args = {
        .callback = hop_timer_cb,
        .arg      = NULL,
        .name     = "csi_hop",
    };

    esp_err_t err = esp_timer_create(&timer_args, &s_hop_timer);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "호핑 타이머 생성 실패: %s", esp_err_to_name(err));
        return;
    }

    uint64_t period_us = (uint64_t)s_dwell_ms * 1000;
    err = esp_timer_start_periodic(s_hop_timer, period_us);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "호핑 타이머 시작 실패: %s", esp_err_to_name(err));
        esp_timer_delete(s_hop_timer);
        s_hop_timer = NULL;
        return;
    }

    ESP_LOGI(TAG, "호핑 타이머 시작됨: 주기=%lu ms, 채널 수=%u",
             (unsigned long)s_dwell_ms, (unsigned)s_hop_count);
}

/* ---- ADR-029: NDP 프레임 주입 스텁 ---- */

esp_err_t csi_inject_ndp_frame(void)
{
    /*
     * TODO: 적절한 802.11 Null Data Packet 프레임을 구성합니다.
     *
     * 실제 NDP는 프리앰블 전용(공중 시간 약 24us, 페이로드 없음)이며,
     * ADR-029에 설명된 센싱 전용 TX 메커니즘입니다. 현재는 API 연결을 위해
     * 자리 표시자로서 최소한의 null-data 프레임을 보냅니다.
     *
     * 프레임 구조 (IEEE 802.11 Null Data):
     *   FC (2) | Duration (2) | Addr1 (6) | Addr2 (6) | Addr3 (6) | SeqCtl (2)
     *   = 총 24바이트, 바디 없음, FCS 없음 (하드웨어가 FCS를 추가함).
     */
    uint8_t ndp_frame[24];
    memset(ndp_frame, 0, sizeof(ndp_frame));

    /* 프레임 제어: Type=Data (0x02), Subtype=Null (0x04) -> 0x0048 */
    ndp_frame[0] = 0x48;
    ndp_frame[1] = 0x00;

    /* Duration: 0 (하드웨어가 채우도록 함) */

    /* Addr1 (수신측): 브로드캐스트 */
    memset(&ndp_frame[4], 0xFF, 6);

    /* Addr2 (송신측): 하드웨어에 의해 자신의 MAC 주소로 대체됨 */

    /* Addr3 (BSSID): 브로드캐스트 */
    memset(&ndp_frame[16], 0xFF, 6);

    esp_err_t err = esp_wifi_80211_tx(WIFI_IF_STA, ndp_frame, sizeof(ndp_frame), false);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "NDP 주입 실패: %s", esp_err_to_name(err));
    }

    return err;
}
