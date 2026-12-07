# Phase 1 — Evaluation Feasibility Audit (AI-FoodTrust / testing)

**Project:** AI-FoodTrust  
**Repository audited:** `C:\Users\arnab\OneDrive\Desktop\testing`  
**Branch / HEAD:** `main` / `013c2fd`  
**Audit date:** 2026-12-07  
**Audit type:** read-only evaluation feasibility audit  
**Status:** No evaluation scripts written. No retraining. No model/weight/frontend changes. No metrics computed on training data.

---

## 0. Executive verdict

**A valid unified system-level classification evaluation is not possible from the repository as it currently stands.**

The repository contains two real trained artifacts and a working inference stack, but it does **not** contain a held-out labelled image dataset, a held-out labelled sensor dataset, a paired image+sensor dataset, a train/test split manifest, or any stored batch of predictions with ground-truth labels. The only in-repository CSV files are header-only. The one external sensor CSV found on the Desktop is sensor-only, red-chilli-only, has label-quality issues, and cannot be shown to be independent of the sensor model's training data.

A second, architectural limitation is equally important: **there is no single unified classifier output across the whole system.**

- `POST /api/v1/image/analyze` produces a 4-class image prediction.
- `POST /api/v1/sensor/analyze` produces a 2-class red-chilli prediction.
- `POST /api/v1/analyze` with both inputs runs the two models independently and returns `agreement`; it does **not** produce a fused class or fused probability.
- The legacy `POST /predict` does produce one final class, but its label space is red-chilli-specific (`Authentic Red Chilli`, `Adulterated Red Chilli`, `Not Red Chilli`, `Undefined Object (Not Red Chilli)`) and its reported confidence is a heuristic score, not a calibrated class probability.
- The router (`/api/v1/analyze`) produces a service routing decision, not a food class.

Therefore:

| Evaluation target | Current feasibility |
|---|---|
| Image model, 4-class held-out evaluation | **Conditionally feasible** — only after a genuinely held-out labelled image set exists |
| Sensor model, binary held-out evaluation | **Conditionally feasible** — only after a confirmed independent labelled sensor set exists; red chilli only |
| `/api/v1/analyze` combined system as one classifier | **Not feasible / not defined** — the endpoint intentionally returns two independent heads, not a fused prediction |
| Legacy `/predict` final-verdict point predictions | **Conditionally feasible** — with labelled images/sensor data, but point metrics only; ROC-AUC is not valid for the final confidence |
| Router behaviour | **Conditionally feasible** — with a labelled routing scenario set; not a food-classification metric |
| Overall unified Accuracy / Precision / Recall / F1 / ROC-AUC | **Not currently feasible** |

No metrics are reported in this phase because computing them on the available data would either be training-data evaluation or would require invented labels.

---

## 1. System evaluation architecture

### 1.1 Runtime components actually present

| Component | File / artifact | What it produces | Evaluation relevance |
|---|---|---|---|
| Image classifier | `model/FoodTrust-model.pth` + `foodtrust/image_service.py` | MobileNetV2, 4-class softmax over `Red_Chilli_Adulterated`, `Red_Chilli_Authentic`, `Turmeric_Adulterated`, `Turmeric_Authentic` | Genuine class probabilities; directly evaluable if labelled images exist |
| Sensor classifier | `model/sensor_model.joblib` + `foodtrust/sensor_service.py` | `RandomForestClassifier`, 100 trees, 4 features, 2 classes: `Red_Chilli_Adulterated`, `Red_Chilli_Authentic` | Genuine `predict_proba`; directly evaluable if independent labelled sensor rows exist; red chilli only |
| Optional fusion model | `model/fusion_model.joblib` | **Not present** in the repository | Legacy fusion path is inactive; no fusion evaluation possible |
| ImageNet gatekeeper | Loaded from `torchvision` pretrained weights in `app.py` | 1000-class ImageNet top-1 category + confidence | Legacy-only screening heuristic; not a FoodTrust class classifier |
| Optical analyser | `verdict_agent.py` (`ask_optical_analyzer`) | R/G ratio, R-B difference, chroma, saturation, brightness, Laplacian variance | Hand-crafted heuristic; not a trained FoodTrust classifier |
| Human-review memory | `agent_memory/learned_knowledge.json` | Thresholds, learned patterns, verified cases | Currently empty (0 reviews); not usable as an evaluation dataset |
| Optional LLM agent | `verdict_agent.py` (`Qwen35AgentClient`) | Can override the local legacy verdict if an endpoint/token is configured | Non-deterministic unless pinned; not suitable as the primary evaluation target |
| Deterministic router | `foodtrust/router.py` | Selects `image`, `sensor`, `combined`, `knowledge`, or `clarification` | Evaluable only as routing behaviour, not as food classification |
| Knowledge retriever | `foodtrust/knowledge.py` + `knowledge/food_knowledge.json` | Lexical knowledge answers | Out of scope for classification metrics |

### 1.2 Request workflows

```text
POST /api/v1/image/analyze
  image bytes
    -> ImageAnalysisService.predict_bytes()
    -> 4-class softmax
    -> predicted_class, confidence, probabilities, class_order

POST /api/v1/sensor/analyze
  temperature, humidity, gas, light
    -> SensorAnalysisService.analyze()
    -> 2-class predict_proba
    -> predicted_class, confidence, probabilities

POST /api/v1/analyze
  image and/or sensor values and/or query
    -> route_request()
    -> one of: image | sensor | combined | knowledge | clarification
    -> if combined: image and sensor run independently
    -> returns image result, sensor result, agreement, no fused score

POST /predict  (legacy)
  image + optional telemetry
    -> ImageNet gatekeeper
    -> MobileNetV2 4-class CNN evidence
    -> optical heuristic
    -> optional sensor / fusion adjustment
    -> optional learned-memory adjustment
    -> optional Qwen override
    -> one final class + heuristic confidence
```

### 1.3 Label spaces and system boundaries

The system has **three different label spaces**:

| Output surface | Labels |
|---|---|
| `/api/v1/image/analyze` | `Red_Chilli_Adulterated`, `Red_Chilli_Authentic`, `Turmeric_Adulterated`, `Turmeric_Authentic` |
| `/api/v1/sensor/analyze` | `Red_Chilli_Adulterated`, `Red_Chilli_Authentic` |
| Legacy `/predict` | `Authentic Red Chilli`, `Adulterated Red Chilli`, `Not Red Chilli`, `Undefined Object (Not Red Chilli)` |

Consequences:

1. **Turmeric is image-only.** The sensor model cannot predict turmeric, and the legacy agent's canonical output does not include turmeric. A 4-class unified evaluation across image + sensor + legacy is therefore not meaningful with the current artifacts.
2. **The only cross-component label overlap is red chilli authentic vs adulterated** (plus non-chilli rejection for the legacy gatekeeper/optical path).
3. The combined API's `agreement` field only compares red-chilli labels. For turmeric it returns `not_comparable`.
4. The legacy `/predict` pipeline is red-chilli-specific in its final label set, even though the underlying image model can emit turmeric probabilities.

### 1.4 What "system-level" can mean in this repository

There are three distinct evaluation levels, and they must not be conflated:

| Level | Definition | Current status |
|---|---|---|
| Component-level | Evaluate one model head independently: image 4-class, sensor 2-class | Conditionally feasible with held-out data |
| Workflow-level | Evaluate the legacy `/predict` final verdict as a point classifier | Conditionally feasible with labelled data; point metrics only |
| Router-level | Evaluate whether `/api/v1/analyze` routes a request to the intended service | Conditionally feasible with a labelled scenario set |
| Unified system-level | One class prediction for the whole multimodal system, with one label space and one probability vector | **Not defined by the current `/api/v1` combined endpoint**; the legacy endpoint defines a red-chilli-only point verdict |

---

## 2. Available datasets, labels and prediction outputs

### 2.1 In-repository data

| Path | Size / rows | Contents | Evaluation suitability |
|---|---|---|---|
| `acquired_sensor_datasets/sensor_data.csv` | 188 bytes, **0 data rows** | Header only: `sample_id,timestamp,food_type,adulteration_pct,label,target_class,graded_label,temperature,humidity,gas,light,gas_baseline,delta_gas,readings_averaged,interval_seconds,sensor_source,note` | Empty; unusable |
| `acquired_sensor_datasets/sensor_data_acquisition.csv` | 123 bytes, **0 data rows** | Header only: `timestamp,sample_id,food_type,groundtruth_label,temperature_c,humidity_pct,gas_adc_mq135,light_lux_bh1750,hardware_source` | Empty; unusable |
| `model/FoodTrust-model_classes.json` | 111 bytes | 4-class order only | Class mapping, not data |
| `agent_memory/learned_knowledge.json` | 435 bytes | `total_reviews: 0`, `confirmed_count: 0`, `corrected_count: 0`, `agent_accuracy_pct: null`, no learned patterns, no verified cases | Empty memory; unusable as test data |
| `agent_memory/pending_cases.json` | 1567 bytes | One pending case, image name `70%_Adulterated.jpeg`, model evidence, `agent_verdict: Adulterated Red Chilli`; no human label; image file is **not present** | Not a labelled test sample |
| `tests/helpers.py` | 3762 bytes | Synthetic solid-colour image bytes and fake estimators | Unit-test fixtures only; not evaluation data |
| Image files anywhere in repo | **0 files** (excluding `__pycache__`) | No JPG/JPEG/PNG/WEBP dataset | No image evaluation possible |
| Training scripts | **None** | No `train_vision.py`, `train_sensor.py`, or split manifest | Cannot verify preprocessing/split provenance from source |

The repository's `data_acquisition.py` is ESP32-only and aborts without hardware; it does not generate synthetic sensor data. This explains why the checked-in CSVs are header-only.

### 2.2 External candidates inspected

These are **outside the repository** and are not operational project artifacts.

| Candidate | What was found | Evaluation suitability |
|---|---|---|
| `C:\Users\arnab\OneDrive\Desktop\red_chilli_adulteration_upto_10_percent.csv` | 55 data rows, 11 label groups × 5 rows. Columns: `sample_id,,adulteration_percent,readings,temp_avg,humidity_avg,gas_adc_avg,light_lux_avg`. Labels are embedded in `sample_id` (`0%_Adulterated` … `100%_Adulterated`). `adulteration_percent` is blank for all 55 rows. `readings` is 5 for all rows. No images. No turmeric. | **Not usable as a held-out test set without provenance.** It is sensor-only and is likely related to the sensor model's training data. Even if independent, it is red-chilli-only and needs label correction (`0%` = authentic) and group-aware splitting. |
| `C:\Users\arnab\OneDrive\Desktop\testing-main` | Old project copy. CSVs header-only (`final_sensor_readings.csv` has one header + one data row with incomplete sensor fields; `sensor_data_acquisition.csv` header-only). No images. | Not a dataset |
| `C:\Users\arnab\OneDrive\Desktop\FoodTrust-deployed` | Deployment copy. Only three static icons; model directory has only `FoodTrust-model_classes.json`; no image/sensor dataset. `deployment_knowledge/learned_knowledge.json` has one reviewed case (`logo.png`) but the image is not present and it is not a test set. | Not a dataset |
| `C:\Users\arnab\OneDrive\Desktop\Project-IT`, `TrustChain-AI`, `TrustChain` | Image files are `node_modules`/documentation assets, unrelated to FoodTrust samples | Irrelevant |
| `C:\Users\arnab\OneDrive\Desktop\full_sensor` | Only `full_sensor.ino` firmware | No data |
| Other Desktop folders | No other FoodTrust CSV/dataset found | Not applicable |

### 2.3 External CSV detail and label hazards

The external sensor CSV is especially important because it is the only candidate with multiple labelled sensor rows.

```text
header: sample_id, , adulteration_percent, readings, temp_avg, humidity_avg, gas_adc_avg, light_lux_avg
rows:   55
groups: 0%_Adulterated ... 100%_Adulterated, 5 rows each
```

Problems that must be resolved before any use:

1. **Unknown provenance.** There is no manifest saying whether these rows were used to train `sensor_model.joblib`. The model is a synthetic-data RandomForest, and this CSV is consistent with a synthetic acquisition set. Treating it as a test set would risk training-data leakage.
2. **Label semantics.** `0%_Adulterated` means 0% adulteration, i.e. authentic. The literal string says "Adulterated"; a naive parser would mislabel it.
3. **Empty `adulteration_percent` column.** The numeric percentage is only in the `sample_id` text. The CSV must be cleaned and the label reconstructed explicitly.
4. **Repeated `sample_id`.** Five rows share the same sample label. A random row split would place near-duplicate readings in both train and test. Any split must be grouped by `sample_id` / acquisition batch.
5. **No unique sample/batch ID.** There is no column distinguishing separate physical samples at the same adulteration level. Grouping by the label alone may still mix acquisition sessions.
6. **No images.** It cannot support image, paired, or unified multimodal evaluation.
7. **No turmeric.** It cannot support the image model's turmeric classes or a 4-class unified evaluation.

### 2.4 Existing prediction outputs and probability scores

| Item | Exists? | Notes |
|---|---|---|
| Saved batch predictions | **No** | Predictions are produced at request time and returned; no prediction CSV/JSON is stored |
| Saved probability vectors | **No** | `/api/v1` returns probabilities in the response, but they are not persisted |
| One pending case evidence | Yes, one | `agent_memory/pending_cases.json` has model evidence for one image, but no human label and no image file |
| Image softmax probabilities | Yes, at runtime | `ImageAnalysisService.predict_bytes()` returns a full 4-class probability dictionary |
| Sensor `predict_proba` | Yes, at runtime | `SensorAnalysisService.analyze()` returns a full 2-class probability dictionary |
| Legacy CNN probabilities | Yes, inside evidence | `model_evidence.cnn` stores `p_chilli_adul`, `p_chilli_auth`, etc.; `raw_v_probs` is intentionally removed from the public evidence |
| Legacy final confidence | Yes, but not a probability distribution | Derived from gatekeeper confidence, hard-coded optical rejection confidence (96.5), or a clamped mapping of the combined score; not a calibrated class probability |
| Router scores | **No** | `route_request()` returns a deterministic decision with no probability/score |

The absence of saved predictions is not itself a blocker; an evaluation harness can generate them. The blocker is the absence of **ground-truth labels** and **independent held-out data**.

### 2.5 Dataset sufficiency verdict

| Required data | Present? | Consequence |
|---|---|---|
| Held-out labelled images for 4 image classes | **No** | Image Accuracy/Precision/Recall/F1/Specificity/confusion/ROC-AUC cannot be computed |
| Held-out labelled sensor rows for 2 sensor classes | **No confirmed set** | Sensor binary metrics cannot be computed without provenance |
| Paired image+sensor samples with both labels | **No** | Combined workflow and unified system evaluation cannot be computed |
| Ground truth for `Not Red Chilli` / `Undefined Object` | **No** | Legacy gatekeeper rejection and non-chilli branches cannot be evaluated |
| Router scenario labels | **No** | Router accuracy/confusion cannot be computed |
| Train/test split metadata | **No** | Leakage cannot be ruled out |
| Dataset manifest / provenance | **No** | Test-set independence cannot be asserted |

---

## 3. Prediction / ground-truth mapping per workflow

| Workflow | Actual final prediction field | Prediction label space | Required ground truth | Probability available? | Current data |
|---|---|---|---|---|---|
| `POST /api/v1/image/analyze` | `data.predicted_class` | 4 image classes | One 4-class label per image | Yes: `data.probabilities` (softmax, sums to 1) | No images |
| `POST /api/v1/sensor/analyze` | `data.predicted_class` | 2 red-chilli classes | One binary label per sensor sample | Yes: `data.probabilities` (`predict_proba`) | External CSV only; provenance unconfirmed |
| `POST /api/v1/analyze` — image branch | `data.image.predicted_class` | 4 image classes | 4-class image label | Yes | No images |
| `POST /api/v1/analyze` — sensor branch | `data.sensor.predicted_class` | 2 red-chilli classes | Binary sensor label | Yes | No confirmed sensor test set |
| `POST /api/v1/analyze` — combined | `data.image.predicted_class` and `data.sensor.predicted_class`; `data.agreement` | Two independent label spaces | **Both** image label and sensor label for the same sample | Yes, two separate probability dictionaries; **no fused probability** | No paired data |
| `POST /predict` (legacy) | `class` | 4 legacy canonical classes | 4-class ground truth matching the legacy label space | Final `confidence` is **not** a probability distribution; CNN evidence contains probabilities but the final class may be overridden by gatekeeper/optical/memory/LLM | No labelled images; no memory reviews |
| `route_request()` / `/api/v1/analyze` routing | `data.routing.service` | `image`, `sensor`, `combined`, `knowledge`, `clarification` | Intended service label per request | No scores | No routing test set |

Important mapping rules for any future evaluation:

- Image model classes use underscores (`Red_Chilli_Authentic`); legacy classes use spaces (`Authentic Red Chilli`). They must be harmonized explicitly, not compared as raw strings.
- Sensor classes are red-chilli binary. Never compare sensor output against turmeric labels.
- `0%_Adulterated` in the external CSV must be mapped to authentic, not adulterated.
- The legacy `Not Red Chilli` and `Undefined Object (Not Red Chilli)` classes are **not** equivalent to the image model's 4 classes. They represent gatekeeper/optical rejection outcomes. A legacy evaluation set needs explicit non-chilli/undefined-object examples.

---

## 4. Probability and confidence audit (ROC-AUC prerequisite)

ROC-AUC requires a genuine score or probability per class. The audit therefore separates true model probabilities from heuristic confidences.

| Output | Genuine probability? | Evidence | ROC-AUC suitability |
|---|---|---|---|
| Image `probabilities` | **Yes** | `torch.softmax(logits[0], dim=0)` in `ImageAnalysisService.predict_bytes()`; rounded to 6 decimals | Suitable for multiclass one-vs-rest ROC-AUC |
| Sensor `probabilities` | **Yes** | `estimator.predict_proba([vector])` in `SensorAnalysisService.analyze()` | Suitable for binary ROC-AUC |
| Combined `agreement` | **No** | String comparison of red-chilli labels only | Not a score; no ROC-AUC |
| Legacy final `confidence` | **No, not a probability distribution** | Gatekeeper confidence, hard-coded `96.5` for optical rejection, or clamped mapping of `combined_score` (`50 + ...`, capped) | **Do not compute ROC-AUC on the legacy final confidence** |
| Legacy CNN evidence probabilities | **Yes, component-level** | `ask_vision_cnn_model()` computes softmax over 4 classes | Could support a separate CNN-only ROC-AUC if the evaluation harness exposes those probabilities |
| Router decision | **No** | Deterministic lexical/presence rules | Not applicable |

Conclusion: **ROC-AUC is feasible for the image head and the sensor head only.** It is not valid for the legacy final verdict or for the combined system as currently exposed.

---

## 5. Metric feasibility

### 5.1 Required-deliverable matrix

Legend: **C** = conditionally feasible with genuinely held-out labelled data; **N** = not currently feasible; **NA** = not applicable to that output.

| Required deliverable | Image 4-class | Sensor binary | Combined API | Legacy `/predict` | Router |
|---|---|---|---|---|---|
| Overall Accuracy | C | C | NA (two heads, no single class) | C (point predictions) | C |
| Precision (macro) | C | C | NA | C | C |
| Precision (micro) | C | C | NA | C | C |
| Precision (weighted) | C | C | NA | C | C |
| Recall (macro/micro/weighted) | C | C | NA | C | C |
| F1 (macro/micro/weighted) | C | C | NA | C | C |
| Specificity (per class, macro, weighted) | C | C | NA | C | C |
| Support (per class) | C | C | NA | C | C |
| Confusion matrix | C (4×4) | C (2×2) | Report two matrices separately | C (4×4) | C (5×5) |
| ROC curve / AUC | C (one-vs-rest, macro/micro/weighted) | C (binary) | NA (no fused probability) | **N** (confidence is not a probability distribution) | NA (no scores) |
| Ablation study | C | C | C only per-component on a paired subset | C with frozen configuration | C as routing scenarios |

### 5.2 Image model (4-class)

Feasible metrics **after** a held-out labelled image set exists:

- Accuracy.
- Per-class Precision, Recall, F1, Specificity, Support.
- Macro, micro, and weighted Precision/Recall/F1.
- Macro and weighted Specificity (one-vs-rest).
- 4×4 confusion matrix.
- ROC curves and AUC using the returned softmax probabilities:
  - one-vs-rest per class,
  - macro-average,
  - micro-average,
  - weighted-average.
- Support per class and total N.

Current blocker: **zero labelled images in the repository and zero relevant images found in the inspected external candidates.**

### 5.3 Sensor model (binary, red chilli only)

Feasible metrics **after** an independent labelled sensor set exists:

- Accuracy.
- Precision, Recall, F1 (binary; macro/micro/weighted reduce to the same or prevalence-weighted values).
- Specificity.
- Support for both classes.
- 2×2 confusion matrix.
- ROC curve and AUC using `predict_proba`.

Current blocker: **no confirmed held-out sensor set.** The external CSV is a candidate only if provenance proves it was not used for training; otherwise it is a leakage risk. It is also red-chilli-only and has label-quality problems.

### 5.4 Combined `/api/v1/analyze` workflow

The combined endpoint deliberately does **not** fuse probabilities or emit a single class. It returns:

- `data.image` (4-class result),
- `data.sensor` (2-class result),
- `data.agreement` (only for red chilli; `not_comparable` for turmeric),
- limitations stating that the models run independently.

Therefore:

- A single combined Accuracy/Precision/Recall/F1 is **not defined** for the current system.
- The fair evaluation is:
  1. image metrics on the paired subset,
  2. sensor metrics on the paired subset,
  3. agreement rate and agreement correctness vs ground truth for red-chilli samples,
  4. coverage/partial-response behaviour.
- Any single combined metric would require a **new aggregation rule** (for example, image-wins, sensor-wins, or both-must-agree). That rule would be a new decision layer, not the current system, and must be reported separately.

### 5.5 Legacy `/predict` workflow

The legacy endpoint produces a single final class, so point-prediction metrics are possible **after** labelled data exists:

- Accuracy.
- Per-class Precision/Recall/F1/Specificity/Support.
- Macro/micro/weighted aggregates.
- 4×4 confusion matrix.

But:

- The final `confidence` is not a class probability distribution. **Do not compute ROC-AUC from it.**
- The final class can be overridden by:
  - learned-memory non-chilli precedents (currently none),
  - gatekeeper rejection,
  - optical chilli-profile rejection,
  - optional sensor/fusion adjustment,
  - optional Qwen LLM override.
- For reproducibility, evaluation must pin:
  - `FOODTRUST_AGENT_BACKEND=local_only` (or a pinned endpoint/model),
  - `agent_memory/learned_knowledge.json` (freeze it; do not call `/review` during evaluation),
  - the model artifacts and thresholds.
- The legacy label space is red-chilli-specific. It cannot produce turmeric labels; evaluating it on a 4-class turmeric-inclusive dataset would require treating turmeric as "not red chilli" or excluding it, and must be documented.

### 5.6 Router

The router is deterministic and rule-based. It can be evaluated only as a routing decision:

- Accuracy of `service` selection.
- 5×5 confusion matrix over `image`, `sensor`, `combined`, `knowledge`, `clarification`.
- Per-class precision/recall/F1/support.
- No ROC-AUC (no scores).

Current blocker: no labelled routing scenario set. The existing router tests are unit-level scenario tests, not a representative evaluation set.

### 5.7 Definitions to use

- **Support:** number of true instances of each class in the held-out set.
- **Specificity (multiclass):** for each class, one-vs-rest `TN / (TN + FP)`; also report macro and weighted averages.
- **Macro average:** unweighted mean across classes.
- **Micro average:** aggregate TP/FP/FN across classes (equals accuracy for single-label multiclass).
- **Weighted average:** average weighted by class support.
- **ROC-AUC (multiclass):** one-vs-rest using the genuine softmax probabilities; report per-class, macro, micro, and weighted.
- **95% confidence intervals:** report for primary metrics, ideally bootstrap over samples/groups; do not report a single point estimate as if it were definitive.

---

## 6. Data leakage and split methodology

### 6.1 What exists

**No train/test split methodology exists in the repository.** Specifically:

- No training scripts.
- No split manifest, CSV, JSON, or hash list.
- No `train/`, `val/`, `test/` directories.
- No dataset provenance or collection protocol.
- The image checkpoint is a plain `OrderedDict` state dict (314 keys) with no epoch, optimizer, class, or split metadata.
- The sensor artifact is a bare `RandomForestClassifier` with no training metadata or feature names.
- The only class metadata is `model/FoodTrust-model_classes.json` (class order only).
- No image dataset exists in the repository or in the inspected external candidates.
- The in-repository sensor CSVs are header-only.
- `agent_memory/learned_knowledge.json` has zero reviews, so there is no human-review leakage from the current testing memory.

### 6.2 Leakage risks

| Risk | Status | Required mitigation |
|---|---|---|
| Image test images were used to train `FoodTrust-model.pth` | **Unknown** | Obtain original training data/split or collect an independent test set; compare hashes/perceptual hashes |
| External sensor CSV is the sensor model's training data | **Likely / unconfirmed** | Do not use as test unless provenance proves independence; group split by `sample_id`/batch |
| Repeated sensor rows at the same level leak across a random split | **Present in external CSV** (5 rows per level) | Group split by sample/batch; never random row split |
| Legacy memory/patterns leak evaluation cases | **Not currently**, memory empty | Freeze `learned_knowledge.json`; do not call `/review` during evaluation |
| Threshold tuning on the test set | **Unknown / no protocol** | Fit/choose thresholds only on a separate validation set; freeze before test |
| LLM pretraining contamination | **Possible if Qwen is enabled** | Use local backend for primary evaluation; report LLM-backed results separately |
| Pending case used as ground truth | **No** | It has no human label and no image file; exclude it |

### 6.3 Split requirements for a valid test set

Any future evaluation data must satisfy:

1. **Independence:** test samples were not used for training, threshold calibration, pattern learning, or model selection.
2. **Group awareness:** split by physical sample/batch/session, not by individual row or augmented image.
3. **Label provenance:** labels come from a documented protocol (e.g., known adulteration percentage, lab verification, or expert review), not from the model's own predictions.
4. **Class balance reporting:** report support per class; do not hide rare classes.
5. **No preprocessing leakage:** fit any normalization/calibration only on training/validation data; inference preprocessing is fixed by the existing code.
6. **Frozen artifacts:** record SHA-256 hashes of `FoodTrust-model.pth`, `sensor_model.joblib`, and `FoodTrust-model_classes.json`.
7. **Frozen configuration:** record agent backend, thresholds, memory state, and package versions.

---

## 7. Missing requirements / blockers

### 7.1 Data blockers

1. **Held-out labelled image test set** for the 4 image classes:
   - `Red_Chilli_Adulterated`
   - `Red_Chilli_Authentic`
   - `Turmeric_Adulterated`
   - `Turmeric_Authentic`
   - Must include provenance and must not overlap training data.
2. **Held-out labelled sensor test set** for red-chilli binary classes:
   - `Red_Chilli_Adulterated`
   - `Red_Chilli_Authentic`
   - Real ESP32 readings in the documented units (Celsius, %RH, MQ-135 ADC, lux).
3. **Paired image+sensor test set** with both labels for the same sample, for the combined workflow and any future fusion evaluation.
4. **Non-chilli / undefined-object labelled images** for the legacy gatekeeper/optical rejection branches (`Not Red Chilli`, `Undefined Object (Not Red Chilli)`).
5. **Router scenario set** with intended service labels.
6. **Dataset manifest** with source, acquisition date, device, lighting, sample ID, batch ID, label, and split assignment.

### 7.2 Artifact / architecture blockers

1. **No fusion model** (`model/fusion_model.joblib` is absent). The legacy fusion branch is inactive; only the sensor-adjustment fallback is available.
2. **Sensor model is binary red-chilli only.** It cannot evaluate turmeric; a 4-class sensor head does not exist.
3. **Combined API has no fused output.** It returns two independent results and an agreement string. A unified system metric would require a new aggregation rule.
4. **Legacy final confidence is not a probability.** ROC-AUC on the final verdict is invalid.
5. **Legacy label space is red-chilli-specific.** It does not include turmeric.
6. **LLM override is optional and non-deterministic.** Evaluation must pin the backend or disable it.
7. **Sensor artifact version mismatch.** Trained with scikit-learn 1.9.1, host is 1.7.0; predictions execute but emit an `InconsistentVersionWarning`. Evaluation must record this and treat results as version-sensitive.
8. **No training scripts.** Preprocessing and feature order can be verified against inference code only, not against training source.

### 7.3 Output/persistence blockers

1. No stored batch predictions.
2. No stored probability vectors.
3. No stored ground-truth labels.
4. No evaluation manifest or results directory.

These are solvable by an evaluation harness once the data blockers are solved. They are not solved by generating synthetic labels.

---

## 8. Proposed ablation configurations

Ablations must be **inference-time configurations**, not retraining. They must use the same held-out data, the same label harmonization, and the same preprocessing/units. The current production code should not be modified for ablation; an evaluation-only wrapper should reproduce the documented branches or call the existing services with controlled inputs.

### 8.1 Configurations grounded in the actual architecture

| ID | Configuration | Inputs | Actual output | Evaluation target | Status |
|---|---|---|---|---|---|
| E0 | Image softmax only (4-class) | Image | `predicted_class` + 4 probabilities | 4-class metrics + ROC-AUC | Conditional on labelled images |
| E1 | Sensor RandomForest only (binary) | 4 sensor values | `predicted_class` + 2 probabilities | Binary metrics + ROC-AUC | Conditional on independent sensor data; red chilli only |
| E2 | Image + sensor, independent (current `/api/v1/analyze` combined) | Image + sensor | Two independent predictions + `agreement` | Image metrics, sensor metrics on paired subset, agreement rate/correctness | Conditional on paired data; no single combined metric |
| E3 | Legacy local agent, vision-only (gatekeeper + CNN + optical; no sensor, no memory, no LLM) | Image | One legacy class + heuristic confidence | 4-class point metrics; **no ROC-AUC** | Conditional on labelled images; pin `local_only` |
| E4 | Legacy local agent + sensor (no fusion model) | Image + telemetry | One legacy class + heuristic confidence | 4-class point metrics; sensor contribution measured by comparison with E3 | Conditional on paired image+sensor data |
| E5 | Legacy gatekeeper-only screening | Image | Food/powder context vs non-food object; legacy gatekeeper branch | Binary screening metrics | Conditional on labels including non-food/undefined objects |
| E6 | Legacy optical-only rule | Image | Authentic/adulterated/not-red-chilli from R/G and chilli-profile thresholds | Point metrics as a rule baseline | Conditional on labelled images; no training |
| E7 | Optional late fusion model | Image + sensor | Fusion prediction + confidence | Compare with E2/E4 | **Blocked** — `fusion_model.joblib` absent |
| E8 | Router behaviour | Image/sensor/query scenarios | Service category | Routing accuracy/confusion | Conditional on scenario labels |
| E9 | Legacy memory-augmented agent | Image + reviewed precedents | Legacy class | Compare with E3 | **Not meaningful now** — 0 learned patterns/reviews |
| E10 | LLM-backed legacy agent | Image + evidence | Legacy class + LLM confidence | Secondary only; not primary | Conditional on a pinned endpoint/model; report separately |

### 8.2 Fairness rules for the ablation study

1. **Same test set** for all image-based configurations (E0, E2 image head, E3, E4, E5, E6).
2. **Same paired subset** for sensor/combined comparisons (E1, E2 sensor head, E4, E7).
3. **Same label harmonization** across image/legacy labels; document every mapping.
4. **Same sensor units** (Celsius, %RH, MQ-135 ADC, lux); no unit conversion unless explicitly part of a variant.
5. **No test-set tuning.** Thresholds and hyperparameters must be fixed before test evaluation.
6. **No memory updates** during evaluation; freeze `agent_memory/learned_knowledge.json`.
7. **Pin the agent backend.** Primary legacy results should use `local_only`; LLM results are a separate experiment.
8. **Report support and confidence intervals** for every configuration; do not compare point estimates without uncertainty.
9. **ROC-AUC only where genuine probabilities exist** (E0, E1, and CNN-only sub-analysis). Do not compute it for E3/E4/E5/E6/E10 final confidences.
10. **Do not evaluate turmeric with sensor/legacy configurations** that cannot emit turmeric.
11. **Do not call the combined independent workflow a "fusion" model.** It is two heads plus an agreement check.

### 8.3 Ablation questions the current architecture can answer

- Does the image head alone outperform the legacy vision-only agent on the same labelled images?
- Does adding sensor evidence improve the legacy agent on paired red-chilli samples?
- Does the sensor head alone provide useful binary separation on independent sensor data?
- How often do the image and sensor heads agree on paired red-chilli samples, and when they agree, are they correct?
- Does the gatekeeper reduce false positives on non-chilli images, and at what cost to valid spice images?
- Does the optical heuristic add value beyond the CNN, or does it dominate/conflict?
- Does a future fusion model beat independent heads? (Blocked until the artifact exists.)

---

## 9. Exact next implementation steps

These steps are proposed for Phase 2. **Do not implement them until the data provenance questions are answered.** The current phase intentionally stops at the audit.

### Step 0 — Freeze the evaluation baseline

Record:

- `git rev-parse HEAD`
- SHA-256 of `model/FoodTrust-model.pth`, `model/sensor_model.joblib`, `model/FoodTrust-model_classes.json`
- Python, PyTorch, torchvision, scikit-learn, joblib, numpy versions
- Agent backend configuration (`FOODTRUST_AGENT_BACKEND`)
- Contents/hash of `agent_memory/learned_knowledge.json`

Suggested output: `evaluation/manifests/environment.json`.

### Step 1 — Obtain genuinely held-out data

Required directory/manifest layout (proposal):

```text
evaluation/
  data/
    image_test/
      Red_Chilli_Adulterated/
      Red_Chilli_Authentic/
      Turmeric_Adulterated/
      Turmeric_Authentic/
    sensor_test/
      sensor_test.csv
    paired_test/
      paired_test.csv
    router_test/
      router_cases.csv
  manifests/
    environment.json
    dataset_manifest.json
  results/
```

Minimum schemas:

```text
image manifest:
image_path,label,source_id,batch_id,split

sensor_test.csv:
sample_id,temperature,humidity,gas,light,label,source_id,batch_id,split

paired_test.csv:
sample_id,image_path,temperature,humidity,gas,light,image_label,sensor_label,source_id,batch_id,split

router_cases.csv:
case_id,query,has_image,sensor_json,expected_service
```

Rules:

- `split` must be `test` for evaluation rows; do not mix train/validation rows.
- `label` must come from a documented protocol, not from model output.
- Sensor rows must be grouped by `sample_id`/`batch_id`; no random row split.
- Image test images must not be training images; verify with hashes and perceptual hashes.
- Do not use the external CSV as `test` unless its provenance is confirmed and it is not the sensor model's training source.
- Do not synthesize labels or images to fill gaps.

### Step 2 — Write a dataset verifier (not a metrics script yet)

Proposed file: `evaluation/verify_datasets.py`.

It should:

- Validate schemas and required columns.
- Validate label values against the allowed class sets.
- Count support per class.
- Detect duplicate images (SHA-256 and perceptual hash).
- Detect duplicate sensor rows.
- Check `split` consistency and group leakage.
- Emit `evaluation/manifests/dataset_manifest.json`.
- Refuse to proceed if provenance or split fields are missing.

### Step 3 — Evaluate the image head

Proposed file: `evaluation/evaluate_image.py`.

Behaviour:

- Load the model through `ModelRegistry` / `ImageAnalysisService`.
- Iterate the image manifest.
- Call `predict_bytes()`.
- Save `true_label`, `predicted_class`, all class probabilities, image path, and support metadata to `evaluation/results/image_predictions.csv`.
- Compute Accuracy, Precision/Recall/F1 (macro/micro/weighted), Specificity (per class/macro/weighted), Support, 4×4 confusion matrix, and ROC-AUC (per class/macro/micro/weighted).
- Save metrics to `evaluation/results/image_metrics.json`.
- Save ROC curve coordinates and confusion matrix as CSV/PNG.

### Step 4 — Evaluate the sensor head

Proposed file: `evaluation/evaluate_sensor.py`.

Behaviour:

- Load `SensorAnalysisService`.
- Iterate `sensor_test.csv`.
- Call `analyze()` or `predict_proba()` directly.
- Save `true_label`, `predicted_class`, `prob_adulterated`, `prob_authentic` to `evaluation/results/sensor_predictions.csv`.
- Compute binary Accuracy, Precision, Recall, F1, Specificity, Support, 2×2 confusion matrix, ROC curve/AUC.
- Record the scikit-learn version warning in the metrics output.

### Step 5 — Evaluate the legacy `/predict` workflow

Proposed file: `evaluation/evaluate_legacy.py`.

Behaviour:

- Use the Flask test client or a pinned local server.
- Set `FOODTRUST_AGENT_BACKEND=local_only`.
- Freeze `agent_memory/learned_knowledge.json`.
- Send each labelled image (and optional paired telemetry).
- Save `true_label`, `predicted_class`, `confidence`, `authenticity_label`, review flags, and applied patterns to `evaluation/results/legacy_predictions.csv`.
- Compute 4-class point metrics and confusion matrix.
- **Do not compute ROC-AUC from the legacy final confidence.**
- Record the exact label mapping used for `Not Red Chilli` / `Undefined Object`.

### Step 6 — Evaluate routing behaviour

Proposed file: `evaluation/evaluate_router.py`.

Behaviour:

- Load `router_cases.csv`.
- Call `route_request()` with the same image/sensor/query presence flags used by the API.
- Compare `service` to `expected_service`.
- Save routing predictions and a 5×5 confusion matrix.
- Do not call this food classification accuracy; call it routing accuracy.

### Step 7 — Evaluate ablations

Proposed file: `evaluation/evaluate_ablation.py`.

Behaviour:

- Reuse the saved E0/E1/E2 predictions where possible.
- For E3–E6, run the legacy tools with an evaluation-only configuration wrapper:
  - E3: gatekeeper + CNN + optical; disable sensor/memory/LLM.
  - E4: E3 + sensor adjustment.
  - E5: gatekeeper-only screening.
  - E6: optical-only rule.
- E7 is blocked until `model/fusion_model.joblib` exists.
- E8 reuses router results.
- Run a parity check: on a small sample, the evaluation wrapper's full configuration should match production `/predict` output before trusting the ablations.
- Save one row per configuration to `evaluation/results/ablation_metrics.json` with support and confidence intervals.

### Step 8 — Produce the Phase 2 results report

Proposed file: `evaluation/PHASE_2_RESULTS.md`.

It must include:

- Dataset provenance and support table.
- Image 4-class confusion matrix and metrics.
- Sensor binary confusion matrix and metrics.
- Combined workflow: two component matrices + agreement table; explicitly no fused score.
- Legacy point-prediction matrix and metrics; explicit "ROC-AUC not applicable" note.
- Router confusion matrix.
- Ablation table with deltas and confidence intervals.
- Leakage checklist and frozen-configuration record.
- Explicit limitations and non-claims.

### Step 9 — Final acceptance checks

Do not accept the evaluation unless:

- Every test row has a documented ground-truth label.
- No test row was used for training, threshold selection, or memory learning.
- Support is reported for every class.
- Image and sensor metrics use genuine probabilities for ROC-AUC.
- Legacy ROC-AUC is either omitted or clearly marked invalid.
- Combined results are reported as two independent heads, not as a fabricated fusion.
- Ablation configurations use the same held-out data and frozen configuration.
- The report distinguishes synthetic/unverified data from real-world data.

---

## 10. Limitations and non-claims

1. **No metrics are reported in Phase 1.** This document is a feasibility audit, not an evaluation result.
2. **No model retraining, weight modification, or frontend change was performed.**
3. **No synthetic labels or synthetic results were created.**
4. **No metric was computed on training data.**
5. The sensor artifact was loaded only to inspect its metadata (`RandomForestClassifier`, 4 features, 2 classes, 100 estimators, no feature names, scikit-learn version warning). No sensor inference metrics were computed.
6. The image checkpoint was inspected as a state dict only; its training split and preprocessing source are not available.
7. The external CSV is outside the repository. Its provenance, independence, and label quality are unconfirmed. It is not treated as a test set in this audit.
8. The legacy `/predict` final confidence is not a calibrated probability. Any ROC-AUC on it would be misleading.
9. The combined `/api/v1/analyze` endpoint does not fuse models. Calling its output a "system prediction" would misrepresent the implementation.
10. The sensor model cannot evaluate turmeric. The legacy agent cannot emit turmeric. A 4-class unified evaluation is not supported by the current artifacts.
11. The optional Qwen/LLM path can change the legacy final verdict. Unless pinned or disabled, it makes evaluation non-reproducible.
12. The repository's working tree has uncommitted changes and untracked files. This audit adds only `evaluation/PHASE_1_AUDIT.md`; it does not commit or push.

---

## Appendix A — Key file references

| File | Relevance |
|---|---|
| `foodtrust/image_service.py` | 4-class MobileNetV2 inference; softmax probabilities; preprocessing and limitations |
| `foodtrust/sensor_service.py` | 4-feature RandomForest inference; `predict_proba`; sensor aliases/units; synthetic-data warning |
| `foodtrust/router.py` | Deterministic routing; image/sensor/combined/knowledge/clarification decisions |
| `foodtrust/api.py` | `/api/v1` contracts; combined independent execution; partial/error envelopes; `agreement` logic |
| `foodtrust/registry.py` | Single-load model registry; image/sensor service construction |
| `app.py` | Legacy `/predict`; gatekeeper; sensor/fusion/agent wiring; dataset builder endpoints |
| `verdict_agent.py` | Legacy evidence collection; optical heuristic; score combination; canonical classes; LLM override; human-review memory |
| `data_acquisition.py` | ESP32-only acquisition; ground-truth CSV schema; aborts without hardware |
| `model/FoodTrust-model_classes.json` | Authoritative 4-class order |
| `model/FoodTrust-model.pth` | Plain MobileNetV2 state dict (314 keys), no split/training metadata |
| `model/sensor_model.joblib` | `RandomForestClassifier`, 4 features, 2 red-chilli classes, no feature names |
| `acquired_sensor_datasets/sensor_data.csv` | Header-only |
| `acquired_sensor_datasets/sensor_data_acquisition.csv` | Header-only |
| `agent_memory/learned_knowledge.json` | Zero reviews/patterns; not evaluation data |
| `agent_memory/pending_cases.json` | One unlabelled pending case; image absent |
| `docs/PHASE2_AUDIT.md` | Prior architecture/artifact verification |
| `docs/PHASE2_BACKEND.md` | `/api/v1` contracts and known limitations |
| `docs/PHASE3_FRONTEND.md` | Frontend integration notes and limitations |

## Appendix B — External CSV inspection summary

```text
File: C:\Users\arnab\OneDrive\Desktop\red_chilli_adulteration_upto_10_percent.csv
Data rows: 55
Groups: 0%_Adulterated ... 100%_Adulterated (11 groups, 5 rows each)
Columns: sample_id, <blank>, adulteration_percent, readings,
         temp_avg, humidity_avg, gas_adc_avg, light_lux_avg
adulteration_percent: blank for all 55 rows
readings: 5 for all rows
Images: none
Turmeric rows: none
Split metadata: none
Provenance: unknown; likely related to the sensor model's synthetic training data
```

Do not use this file as a held-out sensor test set until:

1. provenance is confirmed to be independent of `sensor_model.joblib` training,
2. `0%_Adulterated` is mapped to authentic,
3. rows are grouped by sample/batch for splitting,
4. label and unit consistency are verified.

## Appendix C — Metric definitions

| Metric | Definition / note |
|---|---|
| Accuracy | `(TP + TN) / N` for binary; trace of confusion matrix / N for multiclass |
| Precision | `TP / (TP + FP)` per class; macro/micro/weighted aggregates |
| Recall / Sensitivity | `TP / (TP + FN)` per class; macro/micro/weighted aggregates |
| F1 | `2 * Precision * Recall / (Precision + Recall)`; macro/micro/weighted |
| Specificity | `TN / (TN + FP)` per class (one-vs-rest); macro/weighted |
| Support | Number of true instances per class |
| Confusion matrix | Rows = true class, columns = predicted class |
| ROC curve | TPR vs FPR across thresholds, using genuine per-class probabilities |
| ROC-AUC | Area under the ROC curve; binary or one-vs-rest multiclass |
| Macro average | Unweighted mean of per-class metrics |
| Micro average | Aggregate TP/FP/FN across classes; equals accuracy for single-label multiclass |
| Weighted average | Mean of per-class metrics weighted by support |
| Group split | Split by sample/batch/session so near-duplicate readings do not cross train/test |
| Leakage | Test information used in training, threshold selection, or memory learning |

---

**End of Phase 1 audit.**
