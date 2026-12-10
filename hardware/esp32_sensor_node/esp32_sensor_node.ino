/*
 * ==============================================================================
 * FOODTRUST: ESP32 Multimodal IoT Sensor Acquisition Node
 * ==============================================================================
 * This sketch collects real-time environmental telemetry for spice adulteration
 * detection and streams structured data over USB Serial to the FoodTrust app.
 *
 * HARDWARE CONNECTIONS:
 * ------------------------------------------------------------------------------
 * 1. DHT22 (Temperature & Humidity Sensor):
 *    - VCC  -> ESP32 3.3V or 5V
 *    - GND  -> ESP32 GND
 *    - DATA -> ESP32 GPIO 4 (D4) (Add 10k pull-up resistor between VCC and DATA)
 *
 * 2. MQ-135 (Air Quality / Gas Sensor for Chemical & Volatile Adulterants):
 *    - VCC  -> ESP32 5V (Requires 5V for internal heater coil)
 *    - GND  -> ESP32 GND
 *    - AOUT -> ESP32 GPIO 34 (ADC1_CH6 - Analog Input)
 *
 * 3. BH1750 (Digital Ambient Light Sensor for Optical Chamber Calibration):
 *    - VCC  -> ESP32 3.3V
 *    - GND  -> ESP32 GND
 *    - SCL  -> ESP32 GPIO 22 (Default I2C SCL)
 *    - SDA  -> ESP32 GPIO 21 (Default I2C SDA)
 * ------------------------------------------------------------------------------
 *
 * REQUIRED ARDUINO LIBRARIES:
 * - "DHT sensor library" by Adafruit
 * - "BH1750" by Christopher Laws
 * - "ArduinoJson" by Benoit Blanchon (Optional, or using direct stream)
 * ==============================================================================
 */

#include <Wire.h>
#include <DHT.h>
#include <BH1750.h>

// --- PIN DEFINITIONS ---
#define DHTPIN 4          // GPIO 4 for DHT22 Data
#define DHTTYPE DHT22     // DHT 22 (AM2302)
#define MQ135_PIN 34      // GPIO 34 (ADC1) for Analog Gas Reading

// --- SENSOR OBJECTS ---
DHT dht(DHTPIN, DHTTYPE);
BH1750 lightMeter;
bool bh1750_found = false;

// Sample counter
unsigned long sample_count = 0;

void setup() {
    Serial.begin(115200);
    delay(1000);
    
    Serial.println("\n==============================================");
    Serial.println("🌿 FoodTrust ESP32 Sensor Node Initializing...");
    Serial.println("==============================================");

    // 1. Initialize DHT22
    dht.begin();
    Serial.println("✅ DHT22 Temperature & Humidity Sensor initialized on GPIO 4.");

    // 2. Initialize BH1750 Light Sensor via I2C
    Wire.begin(21, 22); // SDA = GPIO 21, SCL = GPIO 22
    if (lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE)) {
        bh1750_found = true;
        Serial.println("✅ BH1750 Ambient Light Sensor initialized on I2C (21, 22).");
    } else {
        Serial.println("⚠️ Warning: BH1750 not detected. Using simulated optical baseline.");
    }

    // 3. Configure MQ-135 Gas Analog Pin
    pinMode(MQ135_PIN, INPUT);
    analogReadResolution(12); // ESP32 12-bit ADC (0 - 4095)
    Serial.println("✅ MQ-135 Gas Sensor configured on GPIO 34 (12-bit ADC).");

    Serial.println("\n[STATUS: READY] Streaming JSON telemetry every 1.5 seconds...\n");
}

void loop() {
    sample_count++;

    // 1. Read DHT22
    float temperature = dht.readTemperature();
    float humidity = dht.readHumidity();
    bool dht_ok = !(isnan(temperature) || isnan(humidity));

    // 2. Read MQ-135 Gas ADC (oversampled; never fabricate fallback values)
    long gas_sum = 0;
    for (int i = 0; i < 8; i++) {
        gas_sum += analogRead(MQ135_PIN);
        delay(5);
    }
    int raw_gas = (int)(gas_sum / 8);

    // 3. Read BH1750 Lux
    float lux = -1.0;
    bool bh_ok = false;
    if (!bh1750_found) {
        bh1750_found = lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE);
    }
    if (bh1750_found) {
        lux = lightMeter.readLightLevel();
        bh_ok = (lux >= 0.0);
    }

    // 4. Output Compact JSON over Serial for Python / App consumption (honest nulls on failure)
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

    delay(1500); // 1.5 second acquisition interval
}
