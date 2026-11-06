import os
import csv
import time
import argparse
from esp32_reader import esp32_reader

OUTPUT_DIR = "acquired_sensor_datasets"
DEFAULT_CSV = os.path.join(OUTPUT_DIR, "sensor_data_acquisition.csv")

def run_data_acquisition(num_samples=10, interval_seconds=1.5, food_type="Chilli", label="Authentic", output_csv=DEFAULT_CSV):
    """
    Physical IoT Data Acquisition Pipeline.
    Streams real-time telemetry from a physically connected ESP32 microcontroller
    (DHT22, MQ-135, BH1750) and logs records into a CSV dataset.
    Aborts if no physical hardware is detected to prevent logging simulated data.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_exists = os.path.exists(output_csv)
    
    print("\n" + "="*60)
    print("[FoodTrust] ESP32 IoT Sensor Data Acquisition Pipeline")
    print("="*60)
    print(f"Target Food Type : {food_type}")
    print(f"Sample Groundtruth: {label}")
    print(f"Acquisition Plan : {num_samples} physical samples (every {interval_seconds}s)")
    print(f"Output Dataset   : {output_csv}")
    print("="*60)

    print("\n[Hardware Check] Scanning for connected ESP32...")
    initial_check = esp32_reader.read_telemetry()
    if not initial_check["is_hardware_connected"]:
        print("\n❌ [ERROR] Physical ESP32 microcontroller was not detected!")
        print("Reason: No active USB serial connection matching ESP32/CH340/CP210x.")
        print("\nPlease:")
        print("  1. Plug your ESP32 into a USB port on this computer.")
        print("  2. Ensure firmware (hardware/esp32_sensor_node.ino) is uploaded.")
        print("  3. Close Arduino IDE Serial Monitor if open.")
        print("  4. Run this script again.")
        print("\nAborting data acquisition: Simulated data logging is disabled.\n")
        return False

    print(f"✅ Hardware Connected: {initial_check['source']}")
    print("Starting real-time sensor recording...\n")

    # Open CSV in append mode
    with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists or os.path.getsize(output_csv) == 0:
            writer.writerow([
                "timestamp", "sample_id", "food_type", "groundtruth_label",
                "temperature_c", "humidity_pct", "gas_adc_mq135", "light_lux_bh1750",
                "hardware_source"
            ])
            print("Created dataset headers in CSV.")

        recorded = 0
        for i in range(1, num_samples + 1):
            telemetry = esp32_reader.read_telemetry()
            
            if not telemetry["is_hardware_connected"]:
                print(f"\n⚠️ [WARNING] Lost connection to ESP32 at sample {i}. Acquisition paused.")
                break

            temp = telemetry["temp"]
            hum = telemetry["hum"]
            gas = telemetry["gas"]
            light = telemetry["light"]
            source = telemetry["source"]
            ts = telemetry["timestamp"]

            if temp is None:
                print(f"[{i:02d}/{num_samples:02d}] Waiting for valid sensor reading from ESP32...")
                time.sleep(interval_seconds)
                continue

            sample_id = f"{food_type[:3].upper()}_{label[:4].upper()}_{int(time.time())}_{i:03d}"
            writer.writerow([ts, sample_id, food_type, label, temp, hum, gas, light, source])
            f.flush()
            recorded += 1

            print(f"[{i:02d}/{num_samples:02d}] {ts} | ID: {sample_id} | "
                  f"Temp: {temp}C | Hum: {hum}% | Gas: {gas} | Light: {light} lux | Source: {source}")
            
            if i < num_samples:
                time.sleep(interval_seconds)

    print("\n" + "="*60)
    print(f"[FoodTrust] Data Acquisition Finished: {recorded} physical records saved to {output_csv}")
    print("="*60 + "\n")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoodTrust ESP32 Sensor Data Acquisition")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to acquire")
    parser.add_argument("--interval", type=float, default=1.5, help="Seconds between sensor reads")
    parser.add_argument("--food", type=str, default="Chilli", help="Food type (Chilli, Turmeric, Clove)")
    parser.add_argument("--label", type=str, default="Authentic", help="Authentic or Adulterated")
    parser.add_argument("--output", type=str, default=DEFAULT_CSV, help="Output CSV path")
    args = parser.parse_args()

    run_data_acquisition(
        num_samples=args.samples,
        interval_seconds=args.interval,
        food_type=args.food,
        label=args.label,
        output_csv=args.output
    )
