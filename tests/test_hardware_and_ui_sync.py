"""Tests for ESP32-CAM capture, 30s sensor averaging, session sync, and UI status/button logic."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import unittest
import urllib.error

from flask import Flask

from foodtrust.api import register_api
from foodtrust.errors import ValidationError
from foodtrust.hardware_bridge import (
    HardwareTimeoutError,
    HardwareUnavailableError,
    check_esp32_cam_status,
    collect_30s_from_reader,
    compute_sensor_averages,
    fetch_esp32_cam_image,
    normalize_camera_url,
    validate_30s_collection_payload,
)
from tests.helpers import FakeImageService, FakeKnowledgeService, FakeRegistry, FakeSensorService, image_bytes

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX_HTML_PATH = os.path.join(REPO_ROOT, "templates", "index.html")


class _FakeHttpResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeSerialReader:
    def __init__(self, packets):
        self._packets = list(packets)
        self._idx = 0

    def read_telemetry(self):
        if self._idx < len(self._packets):
            pkt = self._packets[self._idx]
            self._idx += 1
            return pkt
        return self._packets[-1]


def _make_app(*, camera_opener=None):
    app = Flask(__name__)
    app.config.update(TESTING=True, PROPAGATE_EXCEPTIONS=False)
    img_svc = FakeImageService()
    sen_svc = FakeSensorService()
    kn_svc = FakeKnowledgeService()
    register_api(
        app,
        image_service=img_svc,
        sensor_service=sen_svc,
        knowledge_service=kn_svc,
        registry=FakeRegistry(img_svc, sen_svc),
        camera_opener=camera_opener,
    )
    return app


class HardwareBridgeTests(unittest.TestCase):
    def test_normalize_camera_url_accepts_ip_and_rejects_bad_scheme(self):
        self.assertEqual(normalize_camera_url("192.168.1.50"), "http://192.168.1.50/capture")
        self.assertEqual(
            normalize_camera_url("http://192.168.1.50/capture", default_path="/status"),
            "http://192.168.1.50/status",
        )
        with self.assertRaises(ValidationError):
            normalize_camera_url("")
        with self.assertRaises(ValidationError):
            normalize_camera_url("ftp://192.168.1.50/capture")

    def test_camera_status_accepts_plain_text_heartbeat_and_capture_still_works(self):
        jpeg = image_bytes()
        requested_urls = []

        def fake_opener(req, timeout=5.0):
            url = getattr(req, "full_url", str(req))
            requested_urls.append(url)
            if url.endswith("/status"):
                # The deployed ESP32-CAM firmware answers with plain text, not JSON.
                return _FakeHttpResponse(b"  ai-foodtrust   camera is running.  \n")
            return _FakeHttpResponse(jpeg)

        client = _make_app(camera_opener=fake_opener).test_client()
        status_resp = client.get("/camera/status?camera_url=192.168.1.50")
        self.assertEqual(status_resp.status_code, 200)
        status_body = status_resp.get_json()
        self.assertTrue(status_body["ok"])
        self.assertTrue(status_body["data"]["connected"])
        self.assertTrue(status_body["data"]["ready"])
        self.assertEqual(status_body["data"]["board"], "AI-Thinker ESP32-CAM")
        self.assertEqual(status_body["data"]["ip"], "192.168.1.50")
        self.assertEqual(status_body["data"]["status_url"], "http://192.168.1.50/status")
        self.assertIn("http://192.168.1.50/status", requested_urls)

        cap_resp = client.post(
            "/camera/capture",
            json={"camera_url": "192.168.1.50", "session_id": "FT-CAM-001"},
        )
        self.assertEqual(cap_resp.status_code, 200)
        self.assertEqual(cap_resp.data, jpeg)
        self.assertEqual(cap_resp.headers.get("X-Sample-Session-ID"), "FT-CAM-001")
        self.assertIn("http://192.168.1.50/capture", requested_urls)

    def test_camera_status_accepts_repository_firmware_json(self):
        def fake_opener(_req, timeout=5.0):
            return _FakeHttpResponse(
                json.dumps(
                    {"ready": True, "board": "AI-Thinker ESP32-CAM", "ip": "192.168.1.50"}
                ).encode()
            )

        status = check_esp32_cam_status("192.168.1.50", opener=fake_opener)
        self.assertTrue(status["connected"])
        self.assertTrue(status["ready"])
        self.assertEqual(status["board"], "AI-Thinker ESP32-CAM")
        self.assertEqual(status["ip"], "192.168.1.50")

    def test_camera_status_rejects_invalid_payloads(self):
        invalid_bodies = (
            b"",
            b"AI-FoodTrust Camera is offline",
            b"anything else",
            b'{"ready": false}',
            b'{"ready": true',
            b'["ready", true]',
            b"\xff\xfe\x00",
        )
        for body in invalid_bodies:
            with self.subTest(body=body):
                def opener(_req, timeout=5.0, body=body):
                    return _FakeHttpResponse(body)

                with self.assertRaises(HardwareUnavailableError):
                    check_esp32_cam_status("192.168.1.50", opener=opener)

        def http_error_opener(_req, timeout=5.0):
            return _FakeHttpResponse(b"busy", status=503)

        with self.assertRaises(HardwareUnavailableError):
            check_esp32_cam_status("192.168.1.50", opener=http_error_opener)

        def offline_opener(_req, timeout=5.0):
            return _FakeHttpResponse(b"AI-FoodTrust Camera is offline")

        client = _make_app(camera_opener=offline_opener).test_client()
        resp = client.get("/camera/status?camera_url=192.168.1.50")
        self.assertEqual(resp.status_code, 502)
        body = resp.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "hardware_unavailable")
        self.assertEqual(body["error"]["message"], "ESP32-CAM returned an invalid status payload.")

    def test_camera_status_reports_connection_failure_and_timeout(self):
        def connection_failure_opener(_req, timeout=5.0):
            raise urllib.error.URLError("connection refused")

        with self.assertRaises(HardwareUnavailableError):
            check_esp32_cam_status("192.168.1.50", opener=connection_failure_opener)

        client = _make_app(camera_opener=connection_failure_opener).test_client()
        resp = client.get("/camera/status?camera_url=192.168.1.50")
        self.assertEqual(resp.status_code, 502)
        self.assertFalse(resp.get_json()["ok"])

        def timeout_opener(_req, timeout=5.0):
            raise TimeoutError("timed out")

        with self.assertRaises(HardwareTimeoutError):
            check_esp32_cam_status("192.168.1.50", opener=timeout_opener)

        timeout_client = _make_app(camera_opener=timeout_opener).test_client()
        timeout_resp = timeout_client.get("/camera/status?camera_url=192.168.1.50")
        self.assertEqual(timeout_resp.status_code, 504)
        self.assertFalse(timeout_resp.get_json()["ok"])

    def test_camera_timeout_and_corrupt_payload_never_fabricate_image(self):
        def timeout_opener(_req, timeout=5.0):
            raise TimeoutError("timed out")

        with self.assertRaises(HardwareTimeoutError):
            fetch_esp32_cam_image("192.168.1.50", opener=timeout_opener)

        def corrupt_opener(_req, timeout=5.0):
            return _FakeHttpResponse(b"not-a-jpeg")

        client = _make_app(camera_opener=corrupt_opener).test_client()
        cap_resp = client.post("/camera/capture", json={"camera_url": "192.168.1.50"})
        self.assertEqual(cap_resp.status_code, 400)
        self.assertFalse(cap_resp.get_json()["ok"])

    def test_sensor_averaging_and_30s_collection_validation(self):
        readings = [
            {"temperature": 28.0, "humidity": 58.0, "gas": 400.0, "light": 300.0},
            {"temperature": 29.0, "humidity": 60.0, "gas": 420.0, "light": 310.0},
            {"temperature": 30.0, "humidity": 62.0, "gas": 440.0, "light": 320.0},
        ]
        avg = compute_sensor_averages(readings)
        self.assertEqual(avg["temperature"], 29.0)
        self.assertEqual(avg["humidity"], 60.0)
        self.assertEqual(avg["gas"], 420.0)
        self.assertEqual(avg["light"], 310.0)
        self.assertEqual(avg["sample_count"], 3)

        client = _make_app().test_client()
        # Incomplete duration (<30s) must be rejected
        early = client.post(
            "/sensor/collect/average",
            json={"session_id": "FT-30S-001", "elapsed_seconds": 15.0, "readings": readings},
        )
        self.assertEqual(early.status_code, 400)
        self.assertFalse(early.get_json()["ok"])

        # Complete 30s succeeds and binds session_id
        done = client.post(
            "/sensor/collect/average",
            json={"session_id": "FT-30S-001", "elapsed_seconds": 30.1, "readings": readings},
        )
        self.assertEqual(done.status_code, 200)
        body = done.get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["data"]["session_id"], "FT-30S-001")
        self.assertEqual(body["data"]["temperature"], 29.0)

    def test_sensor_averaging_rejects_nan_inf_and_invalid_values(self):
        for bad in (
            [{"temperature": float("nan"), "humidity": 60, "gas": 400, "light": 300}],
            [{"temperature": float("inf"), "humidity": 60, "gas": 400, "light": 300}],
            [{"temperature": 28, "humidity": 120, "gas": 400, "light": 300}],
            [{"temperature": 28, "humidity": 60, "gas": -5, "light": 300}],
            [],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    compute_sensor_averages(bad)

        with self.assertRaises(ValidationError):
            validate_30s_collection_payload(
                {"session_id": "", "elapsed_seconds": 30.5, "readings": [{"temperature": 28, "humidity": 60, "gas": 400, "light": 300}]}
            )

    def test_collect_30s_from_reader_handles_completion_and_disconnect(self):
        now = [0.0]

        def fake_clock():
            return now[0]

        def fake_sleep(dt):
            now[0] += dt

        reader = _FakeSerialReader(
            [
                {"is_hardware_connected": True, "temp": 28.0, "hum": 60.0, "gas": 400, "light": 20.0},
                {"is_hardware_connected": True, "temp": 30.0, "hum": 62.0, "gas": 420, "light": 24.0},
            ]
        )
        res = collect_30s_from_reader(
            reader,
            duration_seconds=30.0,
            interval_seconds=15.0,
            clock=fake_clock,
            sleeper=fake_sleep,
        )
        self.assertEqual(res["sample_count"], 3)
        self.assertAlmostEqual(res["temperature"], 29.33, places=2)

        disconnected_reader = _FakeSerialReader(
            [
                {"is_hardware_connected": True, "temp": 28.0, "hum": 60.0, "gas": 400, "light": 20.0},
                {"is_hardware_connected": False, "temp": None, "hum": None, "gas": None, "light": None},
            ]
        )
        now[0] = 0.0
        with self.assertRaises(HardwareUnavailableError):
            collect_30s_from_reader(
                disconnected_reader,
                duration_seconds=30.0,
                interval_seconds=15.0,
                clock=fake_clock,
                sleeper=fake_sleep,
            )


class FrontendStatusSyncAndButtonTests(unittest.TestCase):
    def test_ui_status_sync_button_state_and_pre_send_validation_in_node(self):
        with open(INDEX_HTML_PATH, "r", encoding="utf-8") as handle:
            html = handle.read()
        scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
        self.assertEqual(len(scripts), 1)
        js_code = scripts[0]

        # Run actual frontend script functions against a minimal DOM + fetch stub in Node.
        harness = r"""
const assert = require('assert');
const vm = require('vm');

function makeElement(id) {
    return {
        id,
        value: '',
        textContent: '',
        innerText: '',
        innerHTML: '',
        className: '',
        disabled: false,
        checked: false,
        readOnly: false,
        open: false,
        src: '',
        files: [],
        style: {},
        listeners: {},
        classList: {
            _set: new Set(),
            toggle(name, force) { if (force) this._set.add(name); else this._set.delete(name); },
            contains(name) { return this._set.has(name); }
        },
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
        appendChild() {},
        scrollIntoView() {},
    };
}

const ids = [
    'start-cam-btn', 'switch-cam-btn', 'stop-cam-btn', 'capture-btn',
    'live-video', 'video-wrapper', 'preview-wrapper', 'controls-container',
    'active-cam-controls', 'results-container', 'loading', 'canvas',
    'galleryInput', 'directCameraInput', 'btn-show-esp-guide', 'esp32-guide-modal',
    'modal-close-btn', 'modal-ok-btn', 'btn-read-esp32', 'chk-auto-sync-esp32',
    'esp32-status-badge', 'esp32-source-info', 'sensor-temp', 'sensor-hum',
    'sensor-gas', 'sensor-light', 'sd-food', 'sd-custom-food-wrap', 'sd-custom-food',
    'sd-pct', 'sd-readings', 'sd-gap', 'sd-target-preview', 'sd-baseline-badge',
    'sd-feedback', 'sd-session-box', 'sd-session-status', 'sd-session-avg',
    'sd-session-log', 'sd-buf-count', 'btn-sd-record', 'btn-sd-buf-add',
    'btn-sd-cancel', 'chk-sd-manual', 'btn-sd-webserial', 'btn-jump-dataset',
    'btn-sd-baseline', 'btn-sd-undo', 'btn-sd-clear', 'sd-count-pill',
    'sd-class-chips', 'sd-tbody', 'sd-note', 'sensor-dataset-panel',
    'api-models-pill', 'intel-session-id', 'btn-new-session', 'intel-image-status',
    'api-image-selected', 'intel-sensor-status', 'intel-sensor-detail',
    'intel-rag-status', 'btn-api-intelligent', 'intel-strategy',
    'intel-knowledge-summary', 'intel-services', 'intel-final-result',
    'api-status', 'api-result', 'preview', 'esp32-cam-url', 'esp32-cam-badge',
    'esp32-cam-info', 'btn-check-esp32-cam', 'btn-capture-esp32-cam',
    'btn-collect-30s', 'btn-cancel-30s', 'sensor-30s-box', 'sensor-30s-status',
    'sensor-30s-bar', 'sensor-30s-detail'
];

const elements = {};
for (const id of ids) elements[id] = makeElement(id);
elements['sd-food'].value = 'Red_Chilli';
elements['sd-pct'].value = '0';
elements['sd-readings'].value = '5';
elements['sd-gap'].value = '30';

let fetchCalls = [];
async function mockFetch(url, options) {
    fetchCalls.push({ url, options });
    if (url === '/api/v1/models/status') {
        return {
            ok: true,
            status: 200,
            headers: { get: () => 'application/json' },
            json: async () => ({
                ok: true,
                data: {
                    image: { available: true },
                    sensor: { available: true },
                    knowledge: { available: true },
                }
            })
        };
    }
    if (url === '/sensor/live') {
        return {
            ok: true,
            status: 200,
            headers: { get: () => 'application/json' },
            json: async () => ({ is_hardware_connected: false, temp: null, hum: null, gas: null, light: null })
        };
    }
    if (url === '/sensor/dataset') {
        return {
            ok: true,
            status: 200,
            headers: { get: () => 'application/json' },
            json: async () => ({ count: 0, recent_rows: [] })
        };
    }
    return {
        ok: true,
        status: 200,
        headers: { get: () => 'application/json' },
        json: async () => ({
            ok: true,
            request_id: 'req-1',
            data: {
                session_id: 'FT-1',
                plan: { strategy: 'image_only', selected_services: ['image'], allowlisted: true, rationale: 'ok' },
                rag: { status: 'matched', summary: 'RAG ok', references: [] },
                final_result: { predicted_class: 'Red_Chilli_Authentic', confidence: 0.9, probabilities: {}, source_model: 'image' },
                explanation: 'Grounded'
            }
        })
    };
}

class FakeFile {
    constructor(parts, name, opts = {}) {
        this.name = name;
        this.type = opts.type || '';
        this.size = parts.reduce((acc, p) => acc + String(p).length, 0);
    }
}
class FakeFormData {
    constructor() { this.entries = []; }
    append(k, v) { this.entries.push([k, v]); }
}

const context = {
    console,
    Date,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Set,
    JSON,
    Promise,
    encodeURIComponent,
    setTimeout,
    clearTimeout,
    setInterval: () => 1,
    clearInterval: () => {},
    navigator: {},
    localStorage: { getItem: () => null, setItem: () => {} },
    URL: { createObjectURL: () => 'blob:test', revokeObjectURL: () => {} },
    File: FakeFile,
    FormData: FakeFormData,
    fetch: mockFetch,
    alert: () => {},
    confirm: () => true,
    window: { addEventListener: () => {} },
    document: {
        getElementById(id) {
            if (!elements[id]) elements[id] = makeElement(id);
            return elements[id];
        },
        querySelectorAll() { return []; },
        createElement(tag) { return makeElement(tag); },
    },
};

vm.runInNewContext(JS_SOURCE, context);

(async () => {
    await new Promise(r => setTimeout(r, 20));

    // 1. Both inputs missing: top badge MUST NOT say Ready; button disabled; RAG stays Ready
    assert.strictEqual(elements['intel-image-status'].textContent, 'Missing');
    assert.strictEqual(elements['intel-sensor-status'].textContent, 'Missing');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Missing | Sensor: Missing');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, true);
    assert.strictEqual(elements['intel-rag-status'].textContent, 'Ready');

    // 2. Partial sensor (only 2 fields) with no image -> invalid, button disabled, RAG stays Ready
    elements['sensor-temp'].value = '28.5';
    elements['sensor-hum'].value = '60.0';
    context.updateModalityStatuses();
    assert.strictEqual(elements['intel-sensor-status'].textContent, 'Invalid');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Missing | Sensor: Invalid');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, true);
    assert.strictEqual(elements['intel-rag-status'].textContent, 'Ready');

    // 3. Complete valid sensor only -> sensor Ready, button ENABLED
    elements['sensor-gas'].value = '412';
    elements['sensor-light'].value = '315';
    context.updateModalityStatuses();
    assert.strictEqual(elements['intel-sensor-status'].textContent, 'Ready');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Missing | Sensor: Ready');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, false);

    // 4. Both image and sensor ready -> both Ready, button ENABLED
    context.setLastSelectedImage(new FakeFile(['jpegdata'], 'sample.jpg', { type: 'image/jpeg' }));
    assert.strictEqual(elements['intel-image-status'].textContent, 'Ready');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Ready | Sensor: Ready');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, false);

    // 5. Clear sensor -> image-only mode still keeps button ENABLED
    elements['sensor-temp'].value = '';
    elements['sensor-hum'].value = '';
    elements['sensor-gas'].value = '';
    elements['sensor-light'].value = '';
    context.updateModalityStatuses();
    assert.strictEqual(elements['intel-sensor-status'].textContent, 'Missing');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Ready | Sensor: Missing');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, false);

    // 6. Pre-send validation blocks partial sensor alongside valid image without calling fetch
    const callsBefore = fetchCalls.length;
    elements['sensor-temp'].value = '29.0';
    context.updateModalityStatuses();
    await context.runIntelligentAnalysis();
    assert.strictEqual(fetchCalls.length, callsBefore);
    assert(elements['api-status'].textContent.includes('Invalid sensor inputs'));

    // 7. Reset clears image and disables button while RAG stays Ready
    context.resetIntelligentSession();
    assert.strictEqual(elements['intel-image-status'].textContent, 'Missing');
    assert.strictEqual(elements['api-models-pill'].textContent, 'Image: Missing | Sensor: Missing');
    assert.strictEqual(elements['btn-api-intelligent'].disabled, true);
    assert.strictEqual(elements['intel-rag-status'].textContent, 'Ready');

    console.log('UI_SYNC_TESTS_OK');
})();
"""
        full_js = f"const JS_SOURCE = {json.dumps(js_code)};\n{harness}"
        proc = subprocess.run(
            ["node"],
            input=full_js,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
        self.assertIn("UI_SYNC_TESTS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
