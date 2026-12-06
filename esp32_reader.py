import json
import time

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

class ESP32SensorReader:
    """
    Automated ESP32 IoT Sensor Interface.
    Auto-detects USB COM ports for ESP32/CH340/CP210x microcontrollers and
    reads live JSON telemetry from physical hardware.
    Returns explicit disconnected status when hardware is not present.
    """
    def __init__(self, baud_rate=115200, timeout=1.8):
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.ser = None
        self.port = None

    def find_esp32_port(self):
        """Scans system COM ports to locate the microcontroller"""
        if not HAS_SERIAL:
            return None

        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            desc = p.description.upper()
            hwid = p.hwid.upper()
            # Match common USB-to-UART bridge chips used on ESP32 & Arduino boards
            if any(k in desc or k in hwid for k in ["CP210", "CH340", "USB-SERIAL", "FTDI", "ESP32", "ARDUINO", "UART"]):
                return p.device
                
        # If any other COM port exists and is not standard PC COM1
        for p in ports:
            if p.device != "COM1":
                return p.device
                
        return None

    def connect(self):
        """Attempts to open serial connection to the ESP32"""
        if not HAS_SERIAL:
            return False

        if self.ser and self.ser.is_open:
            return True

        self.port = self.find_esp32_port()
        if not self.port:
            return False

        try:
            self.ser = serial.Serial(self.port, self.baud_rate, timeout=self.timeout)
            time.sleep(1.0) # Allow ESP32 UART settle time
            return True
        except Exception:
            self.close()
            return False

    def read_telemetry(self):
        """
        Reads one telemetry snapshot from the connected ESP32.
        Returns:
            dict: Telemetry data if connected, or explicit disconnected state (no simulated data).
        """
        if self.connect():
            try:
                # Flush stale queued lines from 30s intervals so we always read a fresh live packet
                self.ser.reset_input_buffer()
                for _ in range(5):
                    raw_line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    if raw_line.startswith('{') and raw_line.endswith('}'):
                        data = json.loads(raw_line)
                        if "temp" not in data and "gas" not in data:
                            continue
                        return {
                            "temp": round(float(data.get("temp")), 1) if data.get("temp") is not None else None,
                            "hum": round(float(data.get("hum")), 1) if data.get("hum") is not None else None,
                            "gas": int(data.get("gas")) if data.get("gas") is not None else None,
                            "light": round(float(data.get("light")), 1) if data.get("light") is not None else None,
                            "source": f"Hardware (ESP32 on {self.port})",
                            "port": self.port,
                            "is_hardware_connected": True,
                            "message": "Connected and streaming live telemetry",
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                        }

                # Connected but waiting for incoming JSON payload
                return {
                    "temp": None,
                    "hum": None,
                    "gas": None,
                    "light": None,
                    "source": f"Hardware (ESP32 on {self.port})",
                    "port": self.port,
                    "is_hardware_connected": True,
                    "message": f"Connected to {self.port}. Waiting for sensor data stream...",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            except Exception as e:
                # Device might have been unplugged mid-stream
                self.close()

        # Explicit disconnected status - NO simulated/fake data
        return {
            "temp": None,
            "hum": None,
            "gas": None,
            "light": None,
            "source": "Disconnected",
            "port": None,
            "is_hardware_connected": False,
            "message": "ESP32 hardware not detected. Connect ESP32 via USB.",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }

    def close(self):
        if self.ser:
            try:
                if self.ser.is_open:
                    self.ser.close()
            except Exception:
                pass
        self.ser = None
        self.port = None

# Global reader instance
esp32_reader = ESP32SensorReader()
