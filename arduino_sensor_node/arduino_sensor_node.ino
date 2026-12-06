/*
 * ==============================================================================
 * FOODTRUST: Sensor Node Firmware (ESP32 & Arduino Uno/Nano Compatible)
 * ==============================================================================
 * Streams real-time DHT22 + MQ-135 + BH1750 telemetry as compact JSON lines at
 * 115200 baud for the FoodTrust Testing Suite (port 5000) and Timed Average
 * Dataset Builder (0%-100% adulteration CSV collection).
 *
 * IMPORTANT: No fake random() fallback data is generated when a sensor fails;
 * failed sensors report JSON `null` so corrupted data never enters sensor_data.csv.
 *
 * HARDWARE WIRING:
 * ------------------------------------------------------------------------------
 * ESP32 DevKit:
 *   - DHT22   : VCC -> 3.3V/5V | GND -> GND | DATA -> GPIO 4 (with 10k pull-up)
 *   - MQ-135  : VCC -> 5V      | GND -> GND | AOUT -> GPIO 34 (ADC1_CH6, 12-bit)
 *   - BH1750  : VCC -> 3.3V    | GND -> GND | SDA  -> GPIO 21 | SCL -> GPIO 22
 *
 * Arduino Uno / Nano:
 *   - DHT22   : VCC -> 5V      | GND -> GND | DATA -> D4 (with 10k pull-up)
 *   - MQ-135  : VCC -> 5V      | GND -> GND | AOUT -> A0 (10-bit scaled x4 to 0..4092)
 *   - BH1750  : VCC -> 3.3V/5V | GND -> GND | SDA  -> A4 | SCL -> A5
 *
 * REQUIRED ARDUINO IDE LIBRARIES (Library Manager):
 *   1. "DHT sensor library" by Adafruit (includes Adafruit Unified Sensor)
 *   2. "BH1750" by Christopher Laws
 * ==============================================================================
 */

#include <Wire.h>
#include <DHT.h>
#include <BH1750.h>

// --- BOARD-AWARE PIN DEFINITIONS ---
#define DHTPIN 4
#define DHTTYPE DHT22

#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32)
  #define FT_IS_ESP32 1
  #define MQ135_PIN 34
#else
  #define FT_IS_ESP32 0
  #define MQ135_PIN A0
#endif

// Preheat MQ-135 at least 2-3 minutes before collecting real dataset samples
const unsigned long STREAM_INTERVAL_MS = 1000;
const int MQ_OVERSAMPLE_COUNT = 16;

DHT dht(DHTPIN, DHTTYPE);
BH1750 lightMeter;
bool bh1750_ready = false;
unsigned long sample_count = 0;

void setup() {
  Serial.begin(115200);
  delay(800);

  dht.begin();

#if FT_IS_ESP32
  Wire.begin(21, 22); // ESP32 I2C: SDA=21, SCL=22
  analogReadResolution(12); // 0..4095
#else
  Wire.begin();       // AVR Uno/Nano hardware I2C: SDA=A4, SCL=A5
#endif

  pinMode(MQ135_PIN, INPUT);
  bh1750_ready = lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);

  Serial.println("{\"status\":\"READY\",\"baud\":115200}");
}

void loop() {
  sample_count++;

  // 1. DHT22 Temperature & Humidity (Adafruit library caches reads faster than 2s cleanly)
  float temperature = dht.readTemperature();
  float humidity = dht.readHumidity();
  bool dht_ok = !(isnan(temperature) || isnan(humidity));

  // 2. MQ-135 Volatile Gas ADC (16-sample mean for clean noise rejection)
  long gas_sum = 0;
  for (int i = 0; i < MQ_OVERSAMPLE_COUNT; i++) {
    gas_sum += analogRead(MQ135_PIN);
    delay(5);
  }
  int raw_gas = (int)(gas_sum / MQ_OVERSAMPLE_COUNT);
#if !FT_IS_ESP32
  raw_gas = raw_gas * 4; // Align 10-bit Uno/Nano (0..1023) to ESP32 12-bit scale (0..4092)
#endif

  // 3. BH1750 Ambient / Chamber Light (Lux)
  float lux = -1.0;
  bool bh_ok = false;
  if (!bh1750_ready) {
    bh1750_ready = lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);
  }
  if (bh1750_ready) {
    lux = lightMeter.readLightLevel();
    bh_ok = (lux >= 0.0);
  }

  // 4. Emit compact 1-line JSON for Python USB Serial & Browser Web Serial
  Serial.print("{\"sample\":");
  Serial.print(sample_count);

  Serial.print(",\"temp\":");
  if (dht_ok) Serial.print(temperature, 1); else Serial.print("null");

  Serial.print(",\"hum\":");
  if (dht_ok) Serial.print(humidity, 1); else Serial.print("null");

  Serial.print(",\"gas\":");
  Serial.print(raw_gas);

  Serial.print(",\"light\":");
  if (bh_ok) Serial.print(lux, 1); else Serial.print("null");

  Serial.print(",\"dht_ok\":");
  Serial.print(dht_ok ? "true" : "false");

  Serial.print(",\"bh_ok\":");
  Serial.print(bh_ok ? "true" : "false");

  Serial.println("}");

  delay(STREAM_INTERVAL_MS);
}
