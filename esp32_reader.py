import json
import time
import random

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

class ESP32SensorReader:
    """
    Automated ESP32 IoT Sensor Interface.
    Auto-detects USB COM ports for ESP32/CH340/CP210x microcontrollers,
    reads streamed JSON telemetry, and falls back to clean simulation when disconnected.
    """
    def __init__(self, baud_rate=115200, timeout=1.0):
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
            # Match common USB-to-UART bridge chips used on ESP32 development boards
            if any(k in desc or k in hwid for k in ["CP210", "CH340", "USB-SERIAL", "FTDI", "ESP32", "UART"]):
                return p.device
                
        # If any COM port exists and isn't COM1, return the first available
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
            time.sleep(1.5) # Allow ESP32 reboot settling time
            return True
        except Exception as e:
            self.ser = None
            return False

    def read_telemetry(self):
        """
        Reads one telemetry snapshot.
        Returns:
            dict: {"temp": float, "hum": float, "gas": float, "light": float, "source": str, "port": str}
        """
        if self.connect():
            try:
                # Read line from ESP32
                raw_line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                if raw_line.startswith('{') and raw_line.endswith('}'):
                    data = json.loads(raw_line)
                    return {
                        "temp": round(float(data.get("temp", 28.0)), 1),
                        "hum": round(float(data.get("hum", 60.0)), 1),
                        "gas": int(data.get("gas", 410)),
                        "light": round(float(data.get("light", 320.0)), 1),
                        "source": f"Hardware (ESP32 on {self.port})",
                        "is_hardware_connected": True,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                    }
            except Exception:
                pass # Fall back to mock if line parse fails

        # Simulated fallback when ESP32 is not physically plugged in
        return {
            "temp": round(27.8 + random.uniform(-0.8, 0.8), 1),
            "hum": round(59.5 + random.uniform(-2.5, 2.5), 1),
            "gas": int(412 + random.randint(-15, 20)),
            "light": round(315.0 + random.uniform(-10.0, 10.0), 1),
            "source": "Simulator (ESP32 unplugged)",
            "is_hardware_connected": False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }

    def close(self):
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

# Global reader instance
esp32_reader = ESP32SensorReader()
