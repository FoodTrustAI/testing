# FoodTrust Sensor Node Sketch (`arduino_sensor_node`)

Open `arduino_sensor_node.ino` directly in **Arduino IDE** (the folder name matches the `.ino` filename as required by Arduino IDE).

## Supported Boards
* **ESP32 DevKit / ESP32-WROOM** (`Tools -> Board -> ESP32 Dev Module`)
* **Arduino Uno / Nano** (`Tools -> Board -> Arduino Uno` or `Arduino Nano`)

## Pin Connections

| Sensor | ESP32 Pin | Arduino Uno / Nano Pin | Notes |
| :--- | :--- | :--- | :--- |
| **DHT22** (`DATA`) | `GPIO 4` | `D4` | Use 10k pull-up resistor between VCC & DATA |
| **MQ-135** (`AOUT`) | `GPIO 34` | `A0` | Power VCC from `5V` for heater coil; warm up 2-3 min before sampling |
| **BH1750** (`SDA`, `SCL`) | `GPIO 21`, `GPIO 22` | `A4`, `A5` | Power VCC from `3.3V` |

## Required Libraries (Arduino Library Manager)
1. **DHT sensor library** by Adafruit *(install dependencies when prompted)*
2. **BH1750** by Christopher Laws

## Serial JSON Output (`115200` baud)
```json
{"sample":1,"temp":28.4,"hum":59.2,"gas":412,"light":315.0,"dht_ok":true,"bh_ok":true}
```
Notice failed sensors report `null` instead of random numbers so invalid data never enters `sensor_data.csv`.
