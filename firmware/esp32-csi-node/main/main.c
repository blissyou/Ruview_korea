/**
 * @file main.c
 * @brief ESP32-S3 CSI 노드 — ADR-018 준수 펌웨어.
 *
 * NVS, WiFi STA 모드, CSI 수집 및 UDP 스트리밍을 초기화합니다.
 * CSI 프레임은 ADR-018 바이너리 형식으로 직렬화되어 UDP를 통해
 * 애그리게이터(aggregator)로 전송됩니다.
 */

#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "esp_app_desc.h"
#include "sdkconfig.h"

#include "csi_collector.h"
#include "stream_sender.h"
#include "nvs_config.h"
#include "edge_processing.h"
#include "ota_update.h"
#include "power_mgmt.h"
#include "wasm_runtime.h"
#include "wasm_upload.h"
#include "display_task.h"
#include "mmwave_sensor.h"
#include "swarm_bridge.h"
#ifdef CONFIG_CSI_MOCK_ENABLED
#include "mock_csi.h"
#endif

#include "esp_timer.h"

static const char *TAG = "main";

/* ADR-040: WASM 타이머 핸들 (설정된 간격으로 on_timer 호출). */
static esp_timer_handle_t s_wasm_timer;

/* 런타임 설정 (NVS 또는 Kconfig 기본값에서 로드됨).
 * wasm_upload.c 등 다른 모듈에서 공개키 등에 접근할 수 있도록 전역 변수로 선언. */
nvs_config_t g_nvs_config;

/* 이벤트 그룹 비트 */
#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT      BIT1

static EventGroupHandle_t s_wifi_event_group;
static int s_retry_num = 0;
#define MAX_RETRY 10

static void event_handler(void *arg, esp_event_base_t event_base,
                          int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_retry_num < MAX_RETRY) {
            esp_wifi_connect();
            s_retry_num++;
            ESP_LOGI(TAG, "WiFi 연결 재시도 중 (%d/%d)", s_retry_num, MAX_RETRY);
        } else {
            xEventGroupSetBits(s_wifi_event_group, WIFI_FAIL_BIT);
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, "IP 할당됨: " IPSTR, IP2STR(&event->ip_info.ip));
        s_retry_num = 0;
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static void wifi_init_sta(void)
{
    s_wifi_event_group = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL, &instance_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &event_handler, NULL, &instance_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .threshold.authmode = WIFI_AUTH_WPA2_PSK,
        },
    };

    /* NVS 설정에서 런타임 SSID/비밀번호 복사 */
    strncpy((char *)wifi_config.sta.ssid, g_nvs_config.wifi_ssid, sizeof(wifi_config.sta.ssid) - 1);
    strncpy((char *)wifi_config.sta.password, g_nvs_config.wifi_password, sizeof(wifi_config.sta.password) - 1);

    /* 비밀번호가 비어있으면 Open 인증 사용 */
    if (strlen((char *)wifi_config.sta.password) == 0) {
        wifi_config.sta.threshold.authmode = WIFI_AUTH_OPEN;
    }

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "WiFi STA 초기화됨, SSID 연결 중: %s", g_nvs_config.wifi_ssid);

    /* 연결 대기 */
    EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
        WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
        pdFALSE, pdFALSE, portMAX_DELAY);

    if (bits & WIFI_CONNECTED_BIT) {
        ESP_LOGI(TAG, "WiFi 연결 성공");
    } else if (bits & WIFI_FAIL_BIT) {
        ESP_LOGE(TAG, "%d회 재시도 후 WiFi 연결 실패", MAX_RETRY);
    }
}

void app_main(void)
{
    /* NVS 초기화 */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* 런타임 설정 로드 (NVS 값이 Kconfig 기본값보다 우선함) */
    nvs_config_load(&g_nvs_config);

    const esp_app_desc_t *app_desc = esp_app_get_description();
    ESP_LOGI(TAG, "ESP32-S3 CSI 노드 (ADR-018) — v%s — 노드 ID: %d",
             app_desc->version, g_nvs_config.node_id);

    /* WiFi STA 초기화 (QEMU Mock 모드에서는 RF 하드웨어가 없으므로 건너뜀) */
#ifndef CONFIG_CSI_MOCK_SKIP_WIFI_CONNECT
    wifi_init_sta();
#else
    ESP_LOGI(TAG, "Mock CSI 모드: WiFi 초기화 건너뜀 (CONFIG_CSI_MOCK_SKIP_WIFI_CONNECT)");
#endif

    /* 설정된 대상을 사용하여 UDP 전송기 초기화 */
#ifdef CONFIG_CSI_MOCK_SKIP_WIFI_CONNECT
    ESP_LOGI(TAG, "Mock CSI 모드: UDP 전송기 초기화 건너뜀 (네트워크 없음)");
#else
    if (stream_sender_init_with(g_nvs_config.target_ip, g_nvs_config.target_port) != 0) {
        ESP_LOGE(TAG, "UDP 전송기 초기화 실패");
        return;
    }
#endif

    /* CSI 수집 초기화 */
#ifdef CONFIG_CSI_MOCK_ENABLED
    /* ADR-061: Mock CSI 생성기 시작 (QEMU에서 실제 WiFi CSI를 대체함) */
    esp_err_t mock_ret = mock_csi_init(CONFIG_CSI_MOCK_SCENARIO);
    if (mock_ret != ESP_OK) {
        ESP_LOGE(TAG, "Mock CSI 초기화 실패: %s", esp_err_to_name(mock_ret));
    } else {
        ESP_LOGI(TAG, "Mock CSI 활성화됨 (시나리오=%d)", CONFIG_CSI_MOCK_SCENARIO);
    }
#else
    csi_collector_init();

    /* ADR-073: NVS에 설정된 경우 다중 주파수 채널 호핑 시작. */
    if (g_nvs_config.channel_hop_count > 1) {
        ESP_LOGI(TAG, "채널 호핑 시작: %u 채널, 체류시간=%lu ms",
                 (unsigned)g_nvs_config.channel_hop_count,
                 (unsigned long)g_nvs_config.dwell_ms);
        csi_collector_set_hop_table(
            g_nvs_config.channel_list,
            g_nvs_config.channel_hop_count,
            g_nvs_config.dwell_ms);
    }
#endif

    /* ADR-039: 엣지 처리 파이프라인 초기화. */
    edge_config_t edge_cfg = {
        .tier              = g_nvs_config.edge_tier,
        .presence_thresh   = g_nvs_config.presence_thresh,
        .fall_thresh       = g_nvs_config.fall_thresh,
        .vital_window      = g_nvs_config.vital_window,
        .vital_interval_ms = g_nvs_config.vital_interval_ms,
        .top_k_count       = g_nvs_config.top_k_count,
        .power_duty        = g_nvs_config.power_duty,
    };
    esp_err_t edge_ret = edge_processing_init(&edge_cfg);
    if (edge_ret != ESP_OK) {
        ESP_LOGW(TAG, "엣지 처리 초기화 실패: %s (엣지 DSP 없이 계속 진행)",
                 esp_err_to_name(edge_ret));
    }

    /* OTA 업데이트 HTTP 서버 초기화 (네트워크 필요). */
    httpd_handle_t ota_server = NULL;
#ifndef CONFIG_CSI_MOCK_SKIP_WIFI_CONNECT
    esp_err_t ota_ret = ota_update_init_ex(&ota_server);
    if (ota_ret != ESP_OK) {
        ESP_LOGW(TAG, "OTA 서버 초기화 실패: %s", esp_err_to_name(ota_ret));
    }
#else
    esp_err_t ota_ret = ESP_ERR_NOT_SUPPORTED;
    ESP_LOGI(TAG, "Mock CSI 모드: OTA 서버 건너뜀 (네트워크 없음)");
#endif

    /* ADR-040: WASM 프로그래밍 가능 센싱 런타임 초기화. */
    esp_err_t wasm_ret = wasm_runtime_init();
    if (wasm_ret != ESP_OK) {
        ESP_LOGW(TAG, "WASM 런타임 초기화 실패: %s", esp_err_to_name(wasm_ret));
    } else {
        /* OTA HTTP 서버에 WASM 업로드 엔드포인트 등록. */
        if (ota_server != NULL) {
            wasm_upload_register(ota_server);
        }

        /* wasm_runtime_on_timer()를 위한 주기적 타이머 시작. */
        esp_timer_create_args_t timer_args = {
            .callback = (void (*)(void *))wasm_runtime_on_timer,
            .arg = NULL,
            .dispatch_method = ESP_TIMER_TASK,
            .name = "wasm_timer",
        };
        esp_err_t timer_ret = esp_timer_create(&timer_args, &s_wasm_timer);
        if (timer_ret == ESP_OK) {
#ifdef CONFIG_WASM_TIMER_INTERVAL_MS
            uint64_t interval_us = (uint64_t)CONFIG_WASM_TIMER_INTERVAL_MS * 1000ULL;
#else
            uint64_t interval_us = 1000000ULL;  /* 기본값: 1초. */
#endif
            esp_timer_start_periodic(s_wasm_timer, interval_us);
            ESP_LOGI(TAG, "WASM on_timer() 주기: %llu ms",
                     (unsigned long long)(interval_us / 1000));
        } else {
            ESP_LOGW(TAG, "WASM 타이머 생성 실패: %s", esp_err_to_name(timer_ret));
        }
    }

    /* ADR-063: mmWave 센서 초기화 (UART 자동 감지). */
    esp_err_t mmwave_ret = mmwave_sensor_init(-1, -1);  /* -1 = 기본 GPIO 핀 사용 */
    if (mmwave_ret == ESP_OK) {
        mmwave_state_t mw;
        if (mmwave_sensor_get_state(&mw)) {
            ESP_LOGI(TAG, "mmWave 센서: %s (caps=0x%04x)",
                     mmwave_type_name(mw.type), mw.capabilities);
        }
    } else {
        ESP_LOGI(TAG, "mmWave 센서 감지되지 않음 (CSI 전용 모드)");
    }

    /* ADR-066: Cognitum Seed용 스웜 브리지(Swarm Bridge) 초기화 (설정된 경우). */
    esp_err_t swarm_ret = ESP_ERR_INVALID_ARG;
#ifndef CONFIG_CSI_MOCK_SKIP_WIFI_CONNECT
    if (g_nvs_config.seed_url[0] != '\0') {
        swarm_config_t swarm_cfg = {
            .heartbeat_sec = g_nvs_config.swarm_heartbeat_sec,
            .ingest_sec    = g_nvs_config.swarm_ingest_sec,
            .enabled       = 1,
        };
        strncpy(swarm_cfg.seed_url, g_nvs_config.seed_url, sizeof(swarm_cfg.seed_url) - 1);
        strncpy(swarm_cfg.seed_token, g_nvs_config.seed_token, sizeof(swarm_cfg.seed_token) - 1);
        strncpy(swarm_cfg.zone_name, g_nvs_config.zone_name, sizeof(swarm_cfg.zone_name) - 1);
        swarm_ret = swarm_bridge_init(&swarm_cfg, g_nvs_config.node_id);
        if (swarm_ret != ESP_OK) {
            ESP_LOGW(TAG, "스웜 브리지 초기화 실패: %s", esp_err_to_name(swarm_ret));
        }
    } else {
        ESP_LOGI(TAG, "스웜 브리지 비활성화됨 (seed_url 설정 없음)");
    }
#else
    ESP_LOGI(TAG, "Mock CSI 모드: 스웜 브리지 건너뜀");
#endif

    /* 전원 관리 초기화 */
    power_mgmt_init(g_nvs_config.power_duty);

    /* ADR-045: AMOLED 디스플레이 태스크 시작 (디스플레이가 없는 경우 자동으로 건너뜀). */
#ifdef CONFIG_DISPLAY_ENABLE
    esp_err_t disp_ret = display_task_start();
    if (disp_ret != ESP_OK) {
        ESP_LOGW(TAG, "디스플레이 초기화 반환값: %s", esp_err_to_name(disp_ret));
    }
#endif

    ESP_LOGI(TAG, "CSI 스트리밍 활성 → %s:%d (edge_tier=%u, OTA=%s, WASM=%s, mmWave=%s, swarm=%s)",
             g_nvs_config.target_ip, g_nvs_config.target_port,
             g_nvs_config.edge_tier,
             (ota_ret == ESP_OK) ? "ready" : "off",
             (wasm_ret == ESP_OK) ? "ready" : "off",
             (mmwave_ret == ESP_OK) ? "active" : "off",
             (swarm_ret == ESP_OK) ? g_nvs_config.seed_url : "off");

    /* 메인 루프 — 시스템 유지 */
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(10000));
    }
}
