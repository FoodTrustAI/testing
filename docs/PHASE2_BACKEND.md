# Phase 2 — Deterministic Backend Integration

Integration date: 2026-12-07
Repository: `FoodTrustAI/testing`
Branch: `main`

This phase adds a deterministic, **no-LLM** service layer around the two existing trained
artifacts, without removing the legacy routes or rewriting the frontend. The Phase A audit is in
[`docs/PHASE2_AUDIT.md`](PHASE2_AUDIT.md).

---

## 1. What was built

```text
FoodTrust backend
├── Legacy Flask routes (unchanged behaviour, preserved)
│   ├── GET  /                      UI
│   ├── GET  /sensor/live           ESP32 telemetry
│   ├── GET|DELETE /sensor/dataset
│   ├── POST /sensor/dataset/add
│   ├── POST /sensor/dataset/undo
│   ├── GET  /sensor/dataset/download
│   ├── POST /sensor/release
│   ├── POST /predict               legacy vision + agent verdict
│   ├── POST /review                human review / learning
│   ├── GET  /agent/knowledge
│   ├── DELETE /agent/patterns/<id>
│   ├── POST /deploy/sync
│   └── GET|POST /agent/config
│
└── New deterministic service API (foodtrust/)
    ├── POST /api/v1/analyze        input-aware router
    ├── POST /api/v1/image/analyze  image model only
    ├── POST /api/v1/sensor/analyze sensor model only
    ├── POST /api/v1/knowledge/query lexical knowledge retrieval
    ├── GET  /api/v1/models/status  startup availability / metadata
    └── GET  /api/v1/health
```

New package modules:

| File | Responsibility |
|---|---|
| `foodtrust/errors.py` | Typed safe errors (400/413/415/500/503) with public messages |
| `foodtrust/image_service.py` | One-time MobileNetV2 load, image validation, inference |
| `foodtrust/sensor_service.py` | One-time RandomForest load, 4-feature validation, inference |
| `foodtrust/knowledge.py` | Deterministic lexical retrieval, no embeddings / no LLM |
| `foodtrust/router.py` | Intent + input-presence routing, clarification responses |
| `foodtrust/registry.py` | Process-wide singleton model registry |
| `foodtrust/api.py` | `/api/v1` blueprint, envelopes, error handling |
| `knowledge/food_knowledge.json` | Curated knowledge entries grounded in this repo |
| `tests/` | Unit, API, real-model, and legacy-app tests |

No new endpoint calls OpenAI, Qwen, Gemini, DeepSeek, or any other LLM. No FAISS, vector database,
embedding model, PDF/TXT ingestion, or external retrieval is used.

---

## 2. Model loading and inference

### Startup

`app.py` creates exactly one `ModelRegistry(BASE_DIR)` and calls `load_all()` once at import time.
The legacy `vision_model`, `sensor_model`, and image `transform` now point at the same objects
owned by the registry, so no duplicate model instances are created.

Failures are logged with artifact basenames only. Missing or incompatible artifacts do **not**
crash the Flask process; they are reported by `GET /api/v1/models/status` and by per-request
`503 model_unavailable` responses.

### Image model

- Artifact: `model/FoodTrust-model.pth`
- Architecture: `torchvision.models.mobilenet_v2(weights=None)` with
  `classifier[1] = nn.Linear(1280, 4)`
- Load: `torch.load(..., weights_only=True)` then `load_state_dict(..., strict=True)`
- Device: CPU (CUDA not available on this host)
- Mode: `model.eval()` + `torch.inference_mode()`
- Preprocessing (matches existing inference code):
  `Resize(256) → CenterCrop(224) → ToTensor → Normalize(ImageNet mean/std)`
- Class order: `model/FoodTrust-model_classes.json`:
  `Red_Chilli_Adulterated, Red_Chilli_Authentic, Turmeric_Adulterated, Turmeric_Authentic`
- Output: real softmax probabilities, predicted index/class, confidence, image metadata, limitations

Image validation:

- multipart field `image` (or `file`)
- raw `image/*` body also accepted
- JPEG / PNG / WEBP only
- maximum 10 MB and 25,000,000 pixels
- minimum side 32 px
- Pillow decompression-bomb warning promoted to an error
- client filenames are never used as filesystem paths

Base64 images in JSON are explicitly rejected with `400 validation_error`.

### Sensor model

- Artifact: `model/sensor_model.joblib`
- Type: `sklearn.ensemble.RandomForestClassifier`, 100 estimators
- Input count: exactly 4 (`n_features_in_ == 4`)
- Enforced order: **`temperature, humidity, gas, light`**
- Enforced units (reported, never converted):
  `Celsius, %RH, raw MQ-135 ADC, lux`
- Output: real `predict_proba` row, predicted class, confidence, feature vector, units, metadata

Accepted aliases include:

| Canonical | Aliases |
|---|---|
| `temperature` | `temp`, `temperature_c`, `temp_c`, `temp_avg` |
| `humidity` | `hum`, `humidity_pct`, `humidity_avg`, `humid` |
| `gas` | `gas_adc`, `gas_adc_mq135`, `gas_adc_avg`, `mq135`, `mq_135` |
| `light` | `light_lux`, `light_lux_bh1750`, `light_lux_avg`, `lux` |

Rejected with `400 validation_error`:

- missing fields (partial readings)
- empty payload
- non-numeric strings, booleans, lists, objects
- `NaN`, `inf`, `-inf`
- conflicting values for the same canonical field via different aliases
- nested `sensor` / `telemetry` object that is not an object

The service **never** defaults missing sensor values to `0.0` and never applies a unit conversion.

---

## 3. Routing rules

`POST /api/v1/analyze` selects exactly one outcome using input presence first, then lexical intent:

| Input | Outcome |
|---|---|
| image + complete sensor values | `combined` — both models run independently, no fused score |
| image only | `image` |
| image + incomplete/invalid sensor values | `image` + warning explaining why sensors were skipped |
| complete sensor values only | `sensor` |
| incomplete/invalid sensor values only | `clarification` |
| no model input + food/model/adulteration question | `knowledge` |
| no model input + "analyze my sample" | `clarification` (missing input) |
| greeting / empty / unrecognized text | `clarification` |

Combined requests:

- image and sensor models are called separately
- each result is returned in its own field
- `agreement` is `agree` / `disagree` only when both classes are red-chilli classes, otherwise
  `not_comparable` (turmeric has no sensor class)
- if one model fails, the response is `207 partial` with `ok: false`, the successful result, and a
  sanitized error; the operation is not reported as a success
- if both fail, the response is `503 combined_failed`

---

## 4. API contract

Every `/api/v1` response uses:

```json
{
  "ok": true,
  "service": "image",
  "request_id": "a1b2c3d4e5f6",
  "data": {},
  "warnings": [],
  "error": null
}
```

Failures use `ok: false` and an `error` object:

```json
{
  "ok": false,
  "service": "sensor",
  "request_id": "a1b2c3d4e5f6",
  "data": null,
  "warnings": [],
  "error": {
    "code": "validation_error",
    "message": "Some sensor fields are missing.",
    "details": {"missing_fields": ["humidity"], "required_fields": ["temperature", "humidity", "gas", "light"]}
  }
}
```

Status codes and codes:

| HTTP | `error.code` | Meaning |
|---|---|---|
| 400 | `validation_error` | bad/missing input |
| 413 | `payload_too_large` | upload or body too large |
| 415 | `unsupported_media_type` | unsupported Content-Type |
| 500 | `inference_error` | model ran but failed |
| 503 | `model_unavailable` | artifact missing/incompatible/unloaded |
| 503 | `combined_failed` | both combined models failed |
| 207 | — | combined partial result (`ok: false`, `status: partial`) |

`X-Request-ID` is set on every response. Unexpected exceptions are logged server-side and returned
as a generic message; stack traces and filesystem paths are not exposed.

### Examples

Health and status:

```powershell
curl.exe http://127.0.0.1:5000/api/v1/health
curl.exe http://127.0.0.1:5000/api/v1/models/status
```

Sensor only (JSON, canonical or aliased):

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/v1/sensor/analyze `
  -H "Content-Type: application/json" `
  -d "{\"temperature\":28.4,\"humidity\":59.2,\"gas\":412,\"light\":315.0}"
```

Image only:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/v1/image/analyze `
  -F "image=@C:\path\to\sample.jpg"
```

Combined:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/v1/analyze `
  -F "image=@C:\path\to\sample.jpg" `
  -F "temp=28.4" -F "hum=59.2" -F "gas=412" -F "light=315"
```

Knowledge:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/v1/knowledge/query `
  -H "Content-Type: application/json" `
  -d "{\"query\":\"What classes can the image model predict?\"}"
```

Clarification example:

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/v1/analyze `
  -H "Content-Type: application/json" -d "{\"query\":\"hello\"}"
```

---

## 5. Knowledge retrieval

- Curated file: `knowledge/food_knowledge.json` (15 entries, all grounded in repository files)
- Optional read-only learned patterns: `agent_memory/learned_knowledge.json`
- Method: deterministic token matching and keyword scoring
- No embeddings, no vector DB, no FAISS, no chunking, no PDF/TXT ingestion, no LLM
- Outcomes: `matched`, `ambiguous`, `no_match`
- Every entry returns its `sources` and `limitations`
- The retriever never writes to the learned-pattern file

---

## 6. Legacy fixes (no fabrication)

`verdict_agent.py` was corrected so the legacy path cannot invent evidence:

- `ask_vision_cnn_model()` now raises instead of returning uniform `0.25` probabilities when the
  vision model is missing. `/predict` returns `503` before calling it.
- `ask_sensor_fusion_model()` now:
  - requires all four fields
  - rejects non-numeric and non-finite values
  - returns a clear `sensor_error` when the model is unavailable or inference fails
  - no longer applies invented `gas > 520`, `gas <= 460`, or humidity thresholds
  - no longer exposes raw exception strings in the payload
- `/predict` no longer defaults missing sensor fields to `0.0`; it requires all four or none
- `/predict` returns generic error messages and logs details server-side
- `/agent/knowledge`, dataset summary, and deployment manifest no longer expose absolute paths

`templates/index.html` was **not** modified by this work. It already contained uncommitted user
changes and was left untouched.

---

## 7. Tests actually run

`pytest` is not installed; the suites use the standard library `unittest`.

### 7.1 Unit and API suite (default, large-artifact checks auto-skip when absent)

```powershell
python -m unittest discover -s tests -t .
```

Actual result:

```text
Ran 84 tests in 5.404s
OK (skipped=14)
```

The 14 skips are the 9 legacy-app tests and 5 real-model integration tests, which are opt-in.
This default run also executed the two artifact-contract tests because both artifacts are present
locally; no accuracy claim is derived from them.

Coverage includes:

- router: every routing branch, aliases, clarification, no-LLM assertion
- sensor: exact feature order, aliases, nested payloads, NaN/inf, booleans, conflicts, inference
  wrapping, real artifact contract
- image: strict load, class-mapping validation, softmax real values, non-image input, GIF, tiny
  image, oversized payload, real checkpoint contract
- knowledge: matched/ambiguous/no-match, learned patterns read-only, determinism
- API: envelopes, routing, combined partial/failure, clarification, base64 rejection, unsupported
  media type, error sanitization

### 7.2 Real-model integration suite

```powershell
$env:FOODTRUST_RUN_MODEL_TESTS = "1"
python -m unittest tests.test_model_integration -v
```

Actual result:

```text
Ran 5 tests in 5.278s
OK
```

Confirmed: both artifacts load, image checkpoint strict-loads with 4 classes, sensor model reports
4 features / 100 estimators, probabilities sum to 1.0, feature vector is exactly
`[28.4, 59.2, 412.0, 315.0]`, and the combined endpoint runs both models.

### 7.3 Legacy Flask application suite

```powershell
$env:FOODTRUST_RUN_APP_TESTS = "1"
python -m unittest tests.test_legacy_app -v
```

Actual result:

```text
Ran 9 tests in 23.946s
OK
```

Confirmed: `/` still serves the UI, `/sensor/live` and `/sensor/dataset` still respond, `/predict`
still returns the legacy response shape, partial sensor fields are rejected, complete `temp/hum/gas/light`
is accepted, and the new `/api/v1` routes coexist with the legacy routes.

### 7.4 Not tested

- Real ESP32 hardware telemetry end-to-end
- Independently labelled physical samples
- Any real-world accuracy, calibration, or food-safety claim
- Model training or retraining (no training scripts exist in this repository)

---

## 8. Modified / added files

**Modified**

- `app.py` — registry-based startup, single model instances, new API registration, hardened `/predict`,
  16 MB request cap, safer error responses
- `verdict_agent.py` — removed fabricated probabilities, invented sensor thresholds, silent `0.0`
  defaults, and path/exception leakage
- `requirements.txt` — added `scikit-learn` (required to load `sensor_model.joblib`)

**Added**

- `foodtrust/__init__.py`
- `foodtrust/errors.py`
- `foodtrust/image_service.py`
- `foodtrust/sensor_service.py`
- `foodtrust/knowledge.py`
- `foodtrust/router.py`
- `foodtrust/registry.py`
- `foodtrust/api.py`
- `knowledge/food_knowledge.json`
- `tests/__init__.py`
- `tests/helpers.py`
- `tests/test_router.py`
- `tests/test_sensor_service.py`
- `tests/test_image_service.py`
- `tests/test_knowledge.py`
- `tests/test_api.py`
- `tests/test_model_integration.py`
- `tests/test_legacy_app.py`
- `docs/PHASE2_AUDIT.md`
- `docs/PHASE2_BACKEND.md` (this file)

**Deliberately untouched**

- `templates/index.html` (pre-existing uncommitted user changes)
- existing ESP32 / dataset / review / deploy endpoints
- model artifacts (no retraining, no commit)
- legacy Qwen client code (preserved for backward compatibility; never called by `/api/v1`)

No commit or push was performed. Model weights remain ignored by `.gitignore`
(`model/*.pth`, `model/*.joblib`).

---

## 9. Local run

```powershell
cd C:\Users\arnab\OneDrive\Desktop\testing
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000/` for the existing UI, or call the `/api/v1` endpoints above.

Optional hardware flow: connect the ESP32, then use the existing sensor panel or `/sensor/live`.
The sensor model expects Celsius, %RH, raw MQ-135 ADC, and lux, in the order
`temperature, humidity, gas, light`.

---

## 10. Risks and limitations

| Risk | Status / handling |
|---|---|
| No `train_vision.py` / `train_sensor.py` in repo | Preprocessing and feature order are verified against existing inference code and artifacts, not training source. Documented in every relevant response. |
| Sensor artifact has no `feature_names_in_` | Order is an enforced project convention. The response exposes `feature_order_source`. |
| Sensor artifact trained with scikit-learn 1.9.1, host has 1.7.0 | Load emits `InconsistentVersionWarning`. The warning is captured, logged, and exposed in status/limitations. Predictions execute but must be revalidated. |
| Synthetic sensor dataset | No real-world accuracy claim. Every sensor response includes a synthetic-data limitation. |
| Local sensor CSVs are header-only | No row-level local validation possible. |
| Sensor predicts `Red_Chilli_Adulterated` for many plausible inputs | Observation about this artifact; treated as a bias/synthetic-data risk, not accuracy evidence. |
| Sensor has only red-chilli classes | Turmeric image + sensor is reported as `not_comparable`, not fused. |
| Legacy Qwen client still exists | New router and `/api/v1` never import or call it. Legacy `/predict` retains its previous optional LLM behaviour. |
| ImageNet gatekeeper may download weights at startup | Pre-existing behaviour; unchanged. |
| MQ-135 is not a chemical identifier | Documented; no concentration conversion or chemical threshold is invented. |
| No real hardware validation | Required before any operational claim. |
| Model artifacts are gitignored | CI without artifacts runs unit/API tests only; real-model tests skip unless enabled. |
