import os
import csv
import time
import argparse
from esp32_reader import esp32_reader

OUTPUT_DIR = "acquired_sensor_datasets"
DEFAULT_CSV = os.path.join(OUTPUT_DIR, "sensor_data_acquisition.csv")

def run_data_acquisition(num_samples=10, interval_seconds=1.5, food_type="Chilli", label="Authentic", output_csv=DEFAULT_CSV):
    """
    Automated IoT Data Acquisition Process.
    Streams real-time telemetry from the ESP32 microcontroller (DHT22, MQ-135, BH1750)
    and logs timestamped records into an organized CSV dataset.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_exists = os.path.exists(output_csv)
    
    print("\n" + "="*60)
    print("[FoodTrust] ESP32 IoT Sensor Data Acquisition Pipeline")
    print("="*60)
    print(f"Target Food Type : {food_type}")
    print(f"Sample Groundtruth: {label}")
    print(f"Acquisition Plan : {num_samples} samples (every {interval_seconds}s)")
    print(f"Output Dataset   : {output_csv}")
    print("="*60)

    # Open CSV in append mode
    with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "sample_id", "food_type", "groundtruth_label",
                "temperature_c", "humidity_pct", "gas_adc_mq135", "light_lux_bh1750",
                "hardware_source"
            ])
            print("Created new dataset headers in CSV.")

        print("\nConnecting to microcontroller...")
        for i in range(1, num_samples + 1):
            sample_id = f"{food_type[:3].upper()}_{label[:4].upper()}_{int(time.time())}_{i:03d}"
            telemetry = esp32_reader.read_telemetry()
            
            ts = telemetry["timestamp"]
            temp = telemetry["temp"]
            hum = telemetry["hum"]
            gas = telemetry["gas"]
            light = telemetry["light"]
            source = telemetry["source"]

            writer.writerow([ts, sample_id, food_type, label, temp, hum, gas, light, source])
            f.flush() # Ensure data is immediately written to disk

            print(f"[{i:02d}/{num_samples:02d}] {ts} | ID: {sample_id} | "
                  f"Temp: {temp}C | Hum: {hum}% | Gas: {gas} | Light: {light} lux | Source: {source}")
            
            if i < num_samples:
                time.sleep(interval_seconds)

    print("\n" + "="*60)
    print(f"[SUCCESS] Data Acquisition Complete! Dataset saved at: {output_csv}")
    print("="*60 + "\n")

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
