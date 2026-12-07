# Phase A — Repository Audit (AI-FoodTrust / testing)

Audit date: 2026-12-07
Repository: `FoodTrustAI/testing`
Branch: `main`
HEAD: `013c2fd` (`ui(sensor): make ESP32 Timed Average Dataset Builder collapsible dropdown`)

This audit was produced **before any backend code was modified**. It reflects the files actually
present in the working tree, not assumptions from the task description.

---

## 1. Actual repository structure

```text
testing/
├── app.py                                  # 395 lines, Flask entry point
├── verdict_agent.py                        # 1305 lines, perception tools + agent + knowledge memory
├── esp32_reader.py                         # serial reader for ESP32 JSON telemetry
├── data_acquisition.py                     # CLI CSV acquisition helper
├── README.md
├── requirements.txt                        # Flask, torch, torchvision, Pillow, joblib, numpy, pyserial
├── .gitignore                              # ignores model/*.pth, model/*.joblib, secrets
├── agent_memory/
│   └── learned_knowledge.json              # human-review memory (currently empty)
├── acquired_sensor_datasets/
│   ├── sensor_data.csv                     # header only, no rows
│   └── sensor_data_acquisition.csv         # header only, no rows
├── arduino_sensor_node/
│   ├── arduino_sensor_node.ino             # honest nulls on sensor failure
│   └── README.md
├── hardware/
│   └── esp32_sensor_node.ino               # contains simulated fallback readings
├── model/
│   ├── FoodTrust-model.pth                 # 9,158,795 bytes, untracked/gitignored
│   ├── FoodTrust-model_classes.json        # 4 class names
│   ├── sensor_model.joblib                 # 9,323,977 bytes, untracked/gitignored
│   └── .gitkeep
├── templates/
│   └── index.html                          # 65 KB single-page UI
└── docs/
    └── PHASE2_AUDIT.md
```

### Important discrepancies against the task description

1. **`train_vision.py` and `train_sensor.py` do not exist** in this repository, in git history,
   or anywhere under the parent workspace. The prompt's expected structure is therefore not the
   actual structure.
2. Both model artifacts are **gitignored** and untracked, but they do exist locally in `model/`.
3. `agent_memory/learned_knowledge.json` is tracked but contains no patterns.
4. `templates/index.html` has **uncommitted local modifications** (35 insertions, 400 deletions).
   These are user work and were left untouched.
5. `requirements.txt` does **not** list `scikit-learn`, even though loading
   `sensor_model.joblib` requires it.

---

## 2. Existing architecture

- Single Flask module (`app.py`) with module-level initialization. The app is not a factory.
- `app = Flask(__name__, root_path=BASE_DIR, static_folder=os.path.join(BASE_DIR, "templates"))`
  serves `index.html` from `templates/` via `app.send_static_file`.
- Startup sequence in `app.py`:
  1. Load ImageNet MobileNetV2 **gatekeeper** with pretrained weights
     (`models.MobileNet_V2_Weights.DEFAULT`). This may download weights on first run.
  2. Build a fine-tuned MobileNetV2 and load `model/FoodTrust-model.pth`.
  3. Load `model/sensor_model.joblib` with `joblib.load`.
  4. Optionally load `model/fusion_model.joblib` (file is absent).
  5. Initialize `ESP32SensorReader`.
  6. Build `FoodTrustVerdictAgent` with `SpicePerceptionTools`, `PatternKnowledgeBase`,
     and `Qwen35AgentClient`.
- **Existing LLM integration:** `Qwen35AgentClient` is already present. With the default
  `FOODTRUST_AGENT_BACKEND=auto`, it calls an LLM only if `HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN`
  or an endpoint/token is configured; otherwise it reports `local_neuro_symbolic`. It also reads
  `.agent_secret.json`. This pre-existing path is legacy and must not be expanded into the new
  deterministic router.
- Existing endpoints:
  - `GET /` — UI
  - `GET /sensor/live` — ESP32 telemetry or explicit disconnected status
  - `POST /sensor/release` — close serial port
  - `GET|DELETE /sensor/dataset` — dataset summary/clear
  - `POST /sensor/dataset/add`
  - `POST /sensor/dataset/undo`
  - `GET /sensor/dataset/download`
  - `POST /predict` — image upload (+ optional sensor form fields)
  - `POST /review` — human review / learning
  - `GET /agent/knowledge`
  - `DELETE /agent/patterns/<pattern_id>`
  - `POST /deploy/sync`
  - `GET|POST /agent/config`

---

## 3. Existing image inference flow

1. Frontend captures/selects a JPEG and sends multipart field `image` to `POST /predict`.
2. `app.py` opens it with `PIL.Image.open(file.stream).convert("RGB")`.
3. `FoodTrustVerdictAgent.run_verdict()` calls `SpicePerceptionTools.collect_all_evidence()`.
4. Preprocessing is:
   ```python
   transforms.Resize(256)
   transforms.CenterCrop(224)
   transforms.ToTensor()
   transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
   ```
5. The gatekeeper and the 4-class MobileNetV2 both receive the same tensor.
6. CNN probabilities are interpreted positionally:
   `[Red_Chilli_Adulterated, Red_Chilli_Authentic, Turmeric_Adulterated, Turmeric_Authentic]`.
7. **No image upload validation** (type, size, dimensions) exists.
8. **Fabrication risk:** if `vision_model is None`, `ask_vision_cnn_model()` returns uniform
   probabilities `[0.25, 0.25, 0.25, 0.25]` instead of failing. This violates the Phase 2
   requirement and must be removed.

---

## 4. Existing sensor data flow

- ESP32 sends JSON lines at 115200 baud, e.g.
  `{"sample":1,"temp":28.4,"hum":59.2,"gas":412,"light":315.0,"dht_ok":true,"bh_ok":true}`.
- `esp32_reader.py` maps them to `temp`, `hum`, `gas`, `light`; adds source/port/status.
- Units in firmware and UI:
  - `temp` → °C
  - `hum` → % relative humidity
  - `gas` → raw MQ-135 ADC (ESP32 12-bit)
  - `light` → lux (BH1750)
- Frontend fills `sensor-temp`, `sensor-hum`, `sensor-gas`, `sensor-light`.
- `POST /predict` reads optional form fields `temp`, `hum`, `gas`, `light`. If `temp` is present,
  it builds telemetry and **defaults any missing other field to `0.0`**. This fabricates sensor
  values and must be removed.
- `ask_sensor_fusion_model()` calls the joblib estimator as `[[temp, hum, gas, light]]`.
- If the sensor model is absent or inference fails, the legacy path invents physical thresholds
  (`gas > 520`, `30 <= hum <= 75`) and applies ±scores. This is an invented calibration and must
  not be used by the new services.
- The dataset builder writes rows through `SensorDatasetStore` with canonical columns
  `temperature`, `humidity`, `gas`, `light`, and supports averaged `readings[]`.

### Sensor artifact verification (actually executed)

- Type: `sklearn.ensemble.RandomForestClassifier`
- `n_estimators = 100`, `random_state = 42`, `class_weight='balanced'`
- `n_features_in_ = 4`
- `classes_ = ['Red_Chilli_Adulterated', 'Red_Chilli_Authentic']`
- **No `feature_names_in_`** — the artifact does not declare feature names or order.
- Loading emitted `InconsistentVersionWarning`: the artifact was trained with scikit-learn
  **1.9.1**, while the host environment has **1.7.0**. Predictions still execute, but this is a
  real compatibility risk that must be reported, not hidden.
- The model predicted `Red_Chilli_Adulterated` for several plausible ambient inputs. That is an
  observation about this synthetic artifact, not evidence of real-world accuracy.
- The two local CSVs are **header-only**, so there is no local row-level evidence to re-verify
  feature order, units, or labels.

---

## 5. Existing RAG / knowledge retrieval

- There is **no general food/adulteration knowledge retrieval**. No embeddings, vector database,
  FAISS, chunking, or PDF ingestion exists.
- `PatternKnowledgeBase` is a **case-based human-review memory**:
  - stores verified case signatures,
  - learns threshold adjustments and pattern conditions,
  - retrieves nearest neighbours using handcrafted feature distances,
  - feeds these patterns into the optional Qwen prompt.
- The new "no-LLM RAG" component cannot reuse this as a general knowledge base. It can, however,
  read learned patterns as an optional local knowledge source without calling an LLM.

---

## 6. What is missing for Phase 2

- No separated image inference service.
- No separated sensor inference service.
- No startup-time singleton model registry / no duplicate-instance guarantee.
- No deterministic intent + input router.
- No general knowledge retrieval component.
- No service-level API (`/api/v1/...`) with consistent envelopes and status codes.
- No upload type/size/dimension validation.
- No numeric/NaN/infinite sensor validation.
- No feature-count validation for the sensor artifact.
- No test suite.
- Missing `scikit-learn` in `requirements.txt`.
- Legacy error responses can expose exception strings and absolute filesystem paths
  (`/agent/knowledge` `deployment_dir`, dataset `csv_path`, `/predict` `str(e)`).
- Legacy fallbacks fabricate model outputs and sensor thresholds.

---

## 7. Files that need modification / addition

**Modify**

- `app.py` — use the model registry, register new API, stricter `/predict` validation, safe errors.
- `verdict_agent.py` — remove uniform-probability and invented sensor-threshold fallbacks.
- `requirements.txt` — add `scikit-learn`.

**Add**

- `foodtrust/` package:
  - `errors.py`, `image_service.py`, `sensor_service.py`, `knowledge.py`, `router.py`,
    `registry.py`, `api.py`
- `knowledge/food_knowledge.json` — curated, repo-grounded knowledge entries.
- `tests/` — unit, API, and optional real-model integration tests.
- `docs/PHASE2_BACKEND.md` — architecture, API, run commands, limitations.
- `docs/PHASE2_AUDIT.md` — this file.

**Leave untouched**

- `templates/index.html` (uncommitted user changes).
- Existing ESP32 serial flow and dataset builder endpoints.
- Existing model artifacts (no retraining, no committing).
- Existing Qwen client code (legacy only; new endpoints never call it).

---

## 8. Compatibility risks

| Risk | Impact | Handling |
|---|---|---|
| No training scripts | Cannot independently verify preprocessing/feature order | Mirror existing inference preprocessing; document assumption; enforce artifact shape checks |
| Sensor artifact trained on sklearn 1.9.1, host has 1.7.0 | Possible deserialization/prediction differences | Load with warning capture; expose version warning; do not claim accuracy |
| No `feature_names_in_` on sensor model | Feature order is an external convention | Enforce `temperature, humidity, gas, light`; expose `feature_order_source` |
| Synthetic sensor dataset | No real-world accuracy claim possible | Return explicit limitations on every sensor response |
| CSV files empty | No local validation data | Document; require labelled ESP32 validation |
| Gatekeeper downloads ImageNet weights at import | Startup can fail offline | Pre-existing behavior; not changed in this phase |
| `templates/index.html` uncommitted | Overwriting would destroy user work | Do not edit |
| Legacy `/predict` response shape | Frontend depends on `class`, `confidence`, etc. | Preserve shape and keys |
| Legacy Qwen client | Existing functionality | Keep code, but new router/endpoints are no-LLM |
| Model files gitignored | CI without artifacts cannot run model tests | Unit tests use fakes; real-model tests skip unless artifacts exist |

---

## 9. Audit conclusion

The project is a single-module Flask prototype with two real trained artifacts and a working
legacy `/predict` path. The new architecture can be added **alongside** the legacy path without
rewriting the project. Two critical compatibility facts must guide implementation:

1. **There is no training code in the repository**, so preprocessing and sensor feature order can
   only be verified against the existing inference code, the class JSON, the README, the ESP32
   firmware, and the artifacts themselves.
2. **The sensor artifact declares four features but no feature names**, and was trained with a
   different scikit-learn version. Integration must enforce the order and expose the warning.

No code was modified before this audit was written.
