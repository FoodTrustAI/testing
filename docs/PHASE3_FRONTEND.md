# Phase 3 — Frontend Integration with the No-LLM API v1

This document describes the Phase 3 frontend changes that connect the existing FoodTrust page to
the deterministic `/api/v1` backend added in Phase 2. It records what was changed, how the UI maps
to the API contract, what was actually verified, and what remains manual or unverified.

## Scope

- Modified file: `templates/index.html` only.
- No backend rewrite, no model retraining, no new dependencies, no framework migration.
- No LLM is called by the new UI flows. The legacy `/predict` and agent routes remain untouched
  except for defensive non-JSON error handling in the legacy upload handler.
- Existing webcam / phone-camera / gallery / preview / ESP32 / Web Serial / manual sensor input /
  dataset builder (CSV download, timed averaging, undo, clear) behavior is preserved. The new panel
  only adds controls and reads the image/sensor inputs the page already manages.

## What was added

A new additive panel, `#api-v1-panel` ("Model Analysis (No-LLM API v1)"), with four tabs:

| Tab | Endpoint | Input |
| --- | --- | --- |
| Image | `POST /api/v1/image/analyze` | `multipart/form-data` field `image` |
| Sensor | `POST /api/v1/sensor/analyze` | JSON `{temperature, humidity, gas, light}` |
| Combined | `POST /api/v1/analyze` | `multipart/form-data` image + four sensor fields |
| Knowledge | `POST /api/v1/knowledge/query` | JSON `{query}` |

A model-status pill calls `GET /api/v1/models/status` on page load and shows whether the image and
sensor models are available. It never prints filesystem paths.

The panel is inserted before the existing ESP32 dataset-builder panel, inside the existing layout
container, and uses the page's existing panel, button, pill, and CSS-variable conventions.

### Image selection

The selected/captured `File` is remembered in `lastSelectedImageFile` so image-only and combined
analysis reuse it without re-uploading through the legacy flow:

- `uploadImage(file)` stores the file (also covers gallery/phone/direct camera input).
- The capture handler stores the canvas JPEG before calling `uploadImage`.
- `handleSelectedFile` is wrapped to store the file and then delegate to the original function, so
  legacy `/predict` behavior is unchanged.

### Displayed data

All result values are rendered from the API response; nothing is hardcoded or synthesized:

- Image: `predicted_class`, `confidence`, `probabilities`, `model_type`, `input`, `limitations`.
- Sensor: `predicted_class`, `confidence`, `probabilities`, `features`, `units`, `feature_order`,
  `unit_conversion_applied`, `model_type`, `limitations`.
- Knowledge: `status`, `query`, `answer`, `matches` (type/score/confidence/title/answer/sources/
  limitations), `suggestions`.
- Envelope: `ok`, `service`, `request_id`, `warnings`, and sanitized `error`
  (`code`/`message`/`details`).
- Clarification: `message`, routing `intent`/`reason`, `missing_sensor_fields`, `sensor_errors`,
  `examples`.

All server-provided strings are HTML-escaped before insertion. Internal stack traces are not shown:
non-JSON responses are reported as a generic HTTP status, and HTML error pages are detected and
replaced with "Server returned an HTML error page (HTTP N)".

### States and duplicate prevention

- Buttons are disabled while a request is in flight and a shared `apiBusy` guard blocks duplicate
  submissions (including the Ctrl+Enter shortcut in the knowledge box).
- Status messages distinguish loading, success, validation/clarification, partial combined result,
  and server/network errors.
- Combined partial failure (`HTTP 207`, `ok:false`, `status:"partial"`) renders the successful
  side, shows the failed service, and does not claim a complete/fused result.
- The UI never blends image and sensor probabilities; combined output is two independent results
  plus the backend's agreement/limitation notes.

## API contract assumptions verified

Checked against the actual Phase 2 implementation:

- `/api/v1/analyze` returns `data.image` and/or `data.sensor`; sensor-only requests are served with
  `service:"sensor"` and `data.sensor` (not `data.image`).
- Combined success uses `data.status:"completed"`; partial failure uses top-level
  `status:"partial"`, `HTTP 207`, one populated result, and `error`.
- Clarification is `HTTP 200`, `ok:true`, with `data.status:"clarification"` and no model output.
- Knowledge responses place `status`/`answer`/`matches` at `data` top level.
- Sensor strings are accepted and coerced by the backend; the UI sends the four field values as
  strings and the backend enforces order/aliases/validation.
- The UI does not send base64 JSON images (backend rejects them); images use multipart.

## Verification performed

Environment: Windows, Python 3.11, Node v22.14.0, Flask test client.

1. **JavaScript syntax**: the single inline `<script>` block was extracted and checked with
   `node --check` — passed.
2. **Static DOM/contract check**: confirmed 115/115 `div` balance, one `<script>`/`<style>`, all new
   element IDs present, and all five `/api/v1` endpoint strings present. (`id="preview"` appears
   three times because the existing code replaces the preview `<img>`; this is pre-existing, not
   introduced here.)
3. **API-contract smoke test against the real app** (Flask test client, real checkpoints):
   - `GET /` returned 200 and contains the new panel/endpoints.
   - `GET /api/v1/models/status`: image and sensor `available:true`, `paths_exposed:false`.
   - `POST /api/v1/image/analyze` with a synthetic JPEG: populated class/confidence/probabilities.
   - `POST /api/v1/sensor/analyze` with all four values: `Red_Chilli_Adulterated`, confidence 0.94.
   - `POST /api/v1/analyze` combined: both independent results plus agreement/limitations.
   - `POST /api/v1/analyze` sensor-only: routed to sensor, `data.sensor` populated.
   - `POST /api/v1/analyze` with no inputs: clarification payload.
   - `POST /api/v1/knowledge/query`: matched local answer, no LLM.
   - Invalid sensor input: `400` with sanitized `validation_error`.
4. **Automated test suite** (unchanged backend):
   `python -m unittest discover -s tests -t .` → `Ran 84 tests`, `OK (skipped=14)`.
   With opt-in real-model/app flags
   (`FOODTRUST_RUN_MODEL_TESTS=1`, `FOODTRUST_RUN_APP_TESTS=1`) → `Ran 84 tests`, `OK`.

### Not verified (must be stated honestly)

- No browser automation (Playwright/Selenium are not installed), so interactive layout, tab
  behavior, and visual appearance were not exercised in a real browser by an automated test.
  They should be manually smoke-tested.
- No real ESP32 hardware end-to-end test and no Web Serial test in a browser.
- No independently labelled real-world validation of either model. The sensor dataset is synthetic
  and the sensor artifact emits a scikit-learn version warning (trained 1.9.1, host 1.7.0).
- The image model's confidence is its actual softmax output, not an accuracy guarantee.

## How to run

```powershell
cd C:\Users\arnab\OneDrive\Desktop\testing
python app.py
```

Open `http://127.0.0.1:5000/`, scroll to **Model Analysis (No-LLM API v1)**, then:

1. **Image** — select/capture an image (legacy flow) → *Run Image Analysis*.
2. **Sensor** — populate via ESP32 live telemetry or enable Manual Input → *Run Sensor Analysis*.
3. **Combined** — provide both → *Run Combined Analysis* (partial failures are labeled).
4. **Knowledge** — type a question → *Ask Knowledge API* (or Ctrl+Enter).

Manual checks to perform: tab switching, request de-duplication (double click / Ctrl+Enter),
partial combined failure rendering, and responsive layout on narrow screens.

## Status

Frontend integration implemented and statically/contract verified. No commit or push was performed.
