/*
 * ==============================================================================
 * FOODTRUST: ESP32-CAM (AI-Thinker) Wi-Fi Image Capture Node
 * ==============================================================================
 * Captures one real JPEG frame of Red Chilli powder on HTTP request and serves
 * it to the FoodTrust backend (/camera/capture) on the same local network.
 *
 * Board: AI Thinker ESP32-CAM
 * Endpoints:
 *   GET /status  -> JSON {"ready": true, "board": "AI-Thinker ESP32-CAM", "ip": "..."}
 *   GET /capture -> HTTP 200 image/jpeg frame bytes
 *
 * IMPORTANT:
 * - Replace WIFI_SSID and WIFI_PASSWORD below before uploading.
 * - Never fabricates images; returns HTTP 503 if camera initialization or capture fails.
 * ==============================================================================
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>

// --- WI-FI CREDENTIALS (EDIT BEFORE UPLOAD) ---
const char* WIFI_SSID = "A";
const char* WIFI_PASSWORD = "06092005";

// --- AI-THINKER ESP32-CAM PIN MAP ---
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_PIN      4

WebServer server(80);
bool camera_ready = false;

static void sendCorsHeaders() {
    server.sendHeader("Access-Control-Allow-Origin", "*");
    server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
    server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
    server.sendHeader("Cache-Control", "no-store");
}

static bool initCamera() {
    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;

    if (psramFound()) {
        config.frame_size = FRAMESIZE_SVGA;  // 800x600
        config.jpeg_quality = 10;
        config.fb_count = 2;
        config.grab_mode = CAMERA_GRAB_LATEST;
    } else {
        config.frame_size = FRAMESIZE_VGA;   // 640x480
        config.jpeg_quality = 12;
        config.fb_count = 1;
        config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    }

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        Serial.printf("Camera init failed with error 0x%x\n", err);
        return false;
    }
    return true;
}

void handleStatus() {
    sendCorsHeaders();
    String json = "{\"ready\":";
    json += (camera_ready ? "true" : "false");
    json += ",\"board\":\"AI-Thinker ESP32-CAM\",\"ip\":\"";
    json += WiFi.localIP().toString();
    json += "\"}";
    server.send(camera_ready ? 200 : 503, "application/json", json);
}

void handleCapture() {
    sendCorsHeaders();
    if (!camera_ready) {
        server.send(503, "application/json", "{\"error\":\"Camera not initialized\"}");
        return;
    }

    // Discard one stale buffer so the returned frame reflects the current scene.
    camera_fb_t* stale = esp_camera_fb_get();
    if (stale) {
        esp_camera_fb_return(stale);
    }

    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb || fb->len == 0) {
        if (fb) esp_camera_fb_return(fb);
        server.send(503, "application/json", "{\"error\":\"Camera frame capture failed\"}");
        return;
    }

    server.setContentLength(fb->len);
    server.send(200, "image/jpeg", "");
    WiFiClient client = server.client();
    client.write(fb->buf, fb->len);
    esp_camera_fb_return(fb);
}

void handleOptions() {
    sendCorsHeaders();
    server.send(204);
}

void setup() {
    Serial.begin(115200);
    Serial.setDebugOutput(false);
    delay(500);

    pinMode(FLASH_LED_PIN, OUTPUT);
    digitalWrite(FLASH_LED_PIN, LOW);

    camera_ready = initCamera();

    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.print("Connecting to Wi-Fi");
    unsigned long start = millis();
    while (WiFi.status() != WL_CONNECTED && (millis() - start) < 20000) {
        delay(500);
        Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("ESP32-CAM Ready! Capture URL: http://");
        Serial.print(WiFi.localIP());
        Serial.println("/capture");
    } else {
        Serial.println("ERROR: Wi-Fi connection timed out. Check SSID/password.");
    }

    server.on("/status", HTTP_GET, handleStatus);
    server.on("/capture", HTTP_GET, handleCapture);
    server.on("/status", HTTP_OPTIONS, handleOptions);
    server.on("/capture", HTTP_OPTIONS, handleOptions);
    server.begin();
}

void loop() {
    server.handleClient();
    delay(2);
}
