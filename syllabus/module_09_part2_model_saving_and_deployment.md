# Module IX (Part 2): Saving, Deploying & Maintaining ML Models in Production

> **Syllabus Alignment**: *Module IX — Neural Networks & Model Deployment Basics: Model serialization, serving architectures, Training–Serving Skew, Drift Detection & MLOps.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 2: End-to-End Machine Learning Project** (*Launch, Monitor, and Maintain Your System*, pp. 100–103) & **Chapter 10: Building Neural Networks with PyTorch** (*Saving, Loading & Exporting Models*, pp. 356–359).  
> **Case Study Link**: *Case Study 168 — `models/phishing_voting_ensemble.joblib` + `app.py` (Streamlit Link Checker)*.

---

## Learning Objectives (0-to-100 Roadmap)
By the end of this guide, you will be able to:
1. **Level 0 (Intuition)**: Explain why a trained model sitting in a Jupyter notebook produces zero real-world value, and trace how serialized pipelines power interactive dashboards and production REST APIs.
2. **Level 50 (Mechanics & Math)**: Compare `joblib`, `pickle`, `ONNX`, and `safetensors` (including the **arbitrary code execution security exploit**), eliminate **Training–Serving Skew**, and compute **Population Stability Index (PSI)** and **KS-test** statistics to detect drift.
3. **Level 100 (Engineering & Viva Defense)**: Architect production deployments comparing Streamlit (`app.py`) vs. FastAPI + Docker + Redis live blocklists, batch vs. streaming vs. real-time online vs. edge inference, and CI/CD/CT canary rollouts with automated testing and retraining.

---

## 1. Why Deployment Matters (The Last Mile of ML)

A trained `VotingClassifier` achieving `0.9901` Test F1 inside `phishing_url_detection.ipynb` stops **zero** bank customers from clicking malicious links until it is packaged into a **reliable, low-latency, reproducible software service**.

Aurélien Géron emphasizes in Chapter 2 (pp. 100–103) that reaching the end of training only finishes the *prototype*—production ML requires three ongoing engineering pillars:
1. **Prelaunch Packaging**: Automated tests, schema validation, pinned environments, and stakeholder reports.
2. **Serving Infrastructure**: Loading the exact fitted pipeline in a web UI, REST API, or batch pipeline without skewing features.
3. **Post-Launch Maintenance**: Continuous telemetry for silent upstream failures, **Data Drift**, and **Concept Drift**, backed by automated evaluation and safe canary rollbacks.

---

## 2. Model Serialization Deep Dive (`joblib` vs. `pickle` vs. `ONNX` vs. `safetensors`)

Serialization converts an in-memory fitted Python model object (weights, tree split arrays, scaler means/variances, neighbor KD-trees) into a byte stream on disk—and reconstructs it later in production.

### Format Comparison Matrix

| Format | Native Ecosystem | Speed on Large Arrays | Cross-Language Portable? | Arbitrary Code Exec Risk? | Primary Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`pickle` (`.pkl`)** | Built-in Python | Moderate | ❌ Python-only | **🚨 YES (Critical!)** | Quick local Python objects |
| **`joblib` (`.joblib`)** | Scikit-Learn / SciPy | **Fast** (`mmap_mode='r'`) | ❌ Python-only | **🚨 YES (Critical!)** | **Scikit-Learn pipelines & ensembles** (Case Study 168!) |
| **`torch.save` (`.pt`/`.pth`)** | PyTorch (`state_dict`) | Fast (ZIP archive) | ❌ Python/Torch | **⚠️ YES unless `weights_only=True`** | PyTorch training checkpoints |
| **`safetensors`** | Hugging Face / PyTorch | **Blazing (zero-copy mmap)** | ✅ Multi-lang parsers | **✅ SAFE (Zero code exec!)** | Sharing & loading pretrained Deep Learning / LLM weights |
| **`ONNX` (`.onnx`)** | Open cross-framework graph | **Ultra-fast (`onnxruntime`)** | **✅ Yes** (C++, Go, Java, JS, edge) | **✅ SAFE (Static graph ops)** | Low-latency multi-language / edge production inference |

---

### A. Why Case Study 168 Uses `joblib` (Instead of Raw `pickle`)
In `phishing_url_detection.ipynb`, we persist the entire fitted `VotingClassifier` (`models/phishing_voting_ensemble.joblib`, ~145 KB under `scikit-learn==1.9.1` & `joblib==1.6.0`):
```python
import joblib

joblib.dump(voting_clf, "models/phishing_voting_ensemble.joblib")
loaded_model = joblib.load("models/phishing_voting_ensemble.joblib")
```
Why does Scikit-Learn recommend `joblib` over `pickle`?
1. **NumPy Array Optimization**: Scikit-Learn estimators store parameters inside large contiguous NumPy arrays (KNN training matrices, tree threshold arrays, Random Forest forests). `joblib` writes NumPy buffers directly without slow Python object-by-object overhead.
2. **Built-in Compression (`compress=3`)**: Compresses large Random Forests significantly on disk.
3. **Memory Mapping (`joblib.load(path, mmap_mode='r')`)**: Allows multiple Gunicorn/Uvicorn worker processes on the same server to **share a single read-only copy of huge model arrays in OS virtual memory** instead of duplicating gigabytes of RAM per worker!

---

### B. Security Danger: Arbitrary Code Execution (CWE-502) in `pickle` / `joblib`!
> **High-Yield Viva Security Question**: *"Why must you NEVER run `pickle.load()` or `joblib.load()` on a file downloaded from an untrusted internet source?"*

Because Python's `pickle` format (used internally by `joblib` and default `torch.save`) is **NOT passive data like JSON**—it is a **stack-based virtual machine bytecode language**!
- During deserialization, `pickle` reads opcodes like `GLOBAL` (import any module/function) and `REDUCE` (call that function with arguments) defined by an object's `__reduce__()` hook.
- A malicious `.pkl` or `.joblib` file encodes a `__reduce__()` hook pointing to `os.system` or `subprocess.Popen`, executing arbitrary shell commands on your server **the instant `joblib.load()` runs—before `.predict()` is ever called!**

```text
  UNSAFE: pickle / joblib.load()             SAFE: safetensors / ONNX / weights_only=True
  ===============================             ============================================
  [Bytecode Opcodes: GLOBAL, REDUCE]          [Pure JSON Header + Raw Tensor Byte Offsets]
                 |                                             |
                 v                                             v
   Executes arbitrary Python callables!       Zero code execution; pure numeric array copy!
```

**How Modern ML Fixes This Security Hole**:
1. **PyTorch**: Save only `model.state_dict()` (weights dictionary, not the full model object—Géron Ch. 10, p. 357) and load with `torch.load(path, weights_only=True)` (enforced by default in modern PyTorch!).
2. **Deep Learning / LLMs (`safetensors`)**: Stores a pure JSON metadata header (tensor names, dtypes, shapes, byte offsets) followed by raw contiguous tensor bytes—zero Python bytecode, **impossible to execute code**, plus zero-copy memory-mapping!
3. **Scikit-Learn / Cross-Platform Serving (`ONNX`)**: Exports trained models into a static mathematical operator graph executed by `onnxruntime` (no Python interpreter or `pickle` VM involved!).

```python
# Exporting a Scikit-Learn Pipeline to ONNX (skl2onnx) + Running in onnxruntime
# from skl2onnx import convert_sklearn
# from skl2onnx.common.data_types import FloatTensorType
# onnx_model = convert_sklearn(voting_clf, initial_types=[("float_input", FloatTensorType([None, 4]))])
# with open("models/phishing_ensemble.onnx", "wb") as f:
#     f.write(onnx_model.SerializeToString())
#
# import onnxruntime as rt
# sess = rt.InferenceSession("models/phishing_ensemble.onnx", providers=["CPUExecutionProvider"])
# probs = sess.run(None, {"float_input": X_input.astype(np.float32)})[1]
```

### C. Saving & Exporting PyTorch Neural Networks (Géron Ch. 10, pp. 356–359)
When deploying deep networks instead of Scikit-Learn ensembles, PyTorch offers three persistence tiers:
1. **`state_dict()` Checkpoint (Recommended for Python/PyTorch)**: Saves *only* learned weights & buffers (not fragile pickled Python class paths!):
   ```python
   import torch

   # Save weights safely
   torch.save(model.state_dict(), "models/phishing_mlp_weights.pt")

   # Reload safely (instantiate identical architecture first, then load weights_only=True!)
   model = PhishingMLP()
   model.load_state_dict(torch.load("models/phishing_mlp_weights.pt", weights_only=True))
   model.eval()  # CRITICAL: Switches off Dropout & switches BatchNorm to running stats!
   ```
   *(Forgetting `model.eval()` in production causes nondeterministic predictions because Dropout remains active!)*
2. **TorchScript (`torch.jit.script(model)`)**: Compiles Python model code into a statically typed graph runnable inside C++ servers with zero Python runtime dependency.
3. **ONNX Export (`torch.onnx.export(model, sample_input, "model.onnx")`)**: Standard cross-platform representation for mobile, browser WASM, NVIDIA TensorRT, or multi-language microservices.

### D. Two Subtle Serialization Traps (Géron Ch. 2, p. 101)
1. **Custom Python Classes Must Exist at Load Time**: If your Scikit-Learn pipeline contains a custom transformer (`class URLFeatureExtractor(BaseEstimator, TransformerMixin)`) defined inside a notebook, `joblib.load()` in `app.py` crashes with `AttributeError: Can't get attribute 'URLFeatureExtractor'` unless that exact class is imported from a shared Python module (`src/features.py`) before loading!
2. **Library Version Lock-in**: Saving a model under `scikit-learn==1.9.1`, then loading it on a server running `scikit-learn==1.4.0`, breaks internal tree Cython structs (`InconsistentVersionWarning` or `ValueError`). Always pin dependencies (`requirements.txt`, `uv.lock`, Docker image).

---

## 3. Training–Serving Skew (The #1 Silent Production Bug)

**Training–Serving Skew** occurs whenever the distribution, schema, or preprocessing of data arriving at inference time diverges from what the model saw during training—often outputting **silent garbage predictions without throwing any error!**

### The 4 Classic Causes (and How Case Study 168 Prevents Them!)
1. **Unbundled Preprocessing**: Fitting `StandardScaler` on `X_train`, saving *only* `LogisticRegression` (forgetting the scaler!), and passing raw `domain_age_days=4500` into `.predict()` in production.
   - *Case Study 168 Fix*: `StandardScaler` lives **inside `make_pipeline()`**, which lives **inside `VotingClassifier`**. Saving `voting_clf` guarantees `app.py` feeds raw feature values and scales them identically inside `.predict_proba()`!
2. **Feature Engineering Mismatch**: Training notebook computes `special_char_count` with `r"[^a-zA-Z0-9]"` (counting `:`, `/`, `.`, `-`), while a separate Go/Java backend counts only `?` and `&`.
   - *Case Study 168 Fix*: `app.py`'s `extract_url_features()` strips whitespace and counts `sum(not ch.isalnum() for ch in url)` matching `generate_dataset.py` (`r"[^a-zA-Z0-9]"`) identically across ASCII URLs!
3. **Column Ordering / Schema Drift**: Passing an unlabeled NumPy array `[digits, length, special, age]` instead of `[url_length, digit_count, special_char_count, domain_age_days]` silently feeds digits into URL length!
   - *Case Study 168 Fix*: `extract_url_features()` builds an explicit named `pd.DataFrame(..., columns=FEATURE_COLS)`.
4. **Silent Upstream Failures**: In production, a live WHOIS lookup times out and returns `-1` or `None` for `domain_age_days`. Without strict input validation (`Pydantic`), `-1` looks like a "brand-new suspicious domain" and spikes false positives!

---

## 4. Serving Architectures: Streamlit (`app.py`) vs. FastAPI + Docker

### Architecture A: Interactive Web Dashboard (Streamlit — Case Study 168 `app.py`)
Look at the four key engineering patterns inside Case Study 168's `app.py`:
1. **Path-Safe Loading**: `MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_voting_ensemble.joblib"` works regardless of which directory `streamlit run` is invoked from!
2. **Singleton RAM Caching (`@st.cache_resource`)**:
   ```python
   @st.cache_resource
   def load_ensemble_model():
       return joblib.load(MODEL_PATH)
   ```
   Streamlit re-runs the entire Python script top-to-bottom on every widget keystroke! Without `@st.cache_resource`, every URL typed would reload `.joblib` from disk. Caching keeps the ensemble resident in RAM across reruns and users.
3. **Transparent Justification UI**: Displays not just the final verdict (`st.error` / `st.success`), but the extracted 4-feature table and per-estimator probabilities via `model.named_estimators_["lr" / "dt" / "knn"]`!
4. **Defense-in-Depth Disclaimer**: Explicitly warns security analysts to pair lexical ML heuristics with live threat-intelligence blocklists.

- **Best for**: Internal SOC analyst portals, rapid prototyping, executive/examiner demos.
- **Limitation**: Stateful WebSocket per browser tab; not suited for 50,000 automated SMTP requests/minute from a bank's mail gateway.

### Architecture B: Production REST Microservice (FastAPI + Uvicorn + Docker + Redis)
In a bank's real-time email gateway, an SMTP mail server sends asynchronous HTTP `POST /predict` JSON requests:

```python
# service.py — Production FastAPI Microservice Pattern
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib, pandas as pd

app = FastAPI(title="Phishing URL Risk API", version="1.0.0")
model = joblib.load("models/phishing_voting_ensemble.joblib")  # Loaded once at worker startup!

class URLRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=2048)
    domain_age_days: int = Field(..., ge=0, le=15000)  # Rejects negative/corrupt WHOIS values!

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: URLRequest):
    # Step 1 (Production): Check Redis cache / live blocklists (Google Safe Browsing, PhishTank) first!
    # Step 2: Extract training-identical features with explicit column ordering
    clean_url = req.url.strip()
    df = pd.DataFrame([{
        "url_length": len(clean_url),
        "digit_count": sum(ch.isdigit() for ch in clean_url),
        "special_char_count": sum(not ch.isalnum() for ch in clean_url),
        "domain_age_days": req.domain_age_days,
    }])
    prob = float(model.predict_proba(df)[0, 1])
    return {"is_phishing": prob >= 0.5, "phishing_probability": round(prob, 4)}
```

#### Containerizing with Docker (Eliminating "Works on My Laptop!")
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY models/ ./models/
COPY service.py .
EXPOSE 8000
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```
Deploy behind an API gateway on Kubernetes for **horizontal pod autoscaling**, TLS encryption, rate limiting, and zero-downtime rolling updates!

---

## 5. Inference Modes: Online vs. Batch vs. Streaming vs. Edge

| Serving Pattern | Latency Target | How It Runs | Best When... | Case Study / Real Example |
| :--- | :---: | :--- | :--- | :--- |
| **Real-Time Online (REST/gRPC)** | `5–50 ms` | Synchronous HTTP call per event | User or mail gateway waits on verdict immediately | Checking clicked bank email URLs (`FastAPI`) |
| **Batch Inference** | Minutes–Hours | Scheduled Cron / Airflow / Spark job | Predictions can be precomputed offline | Nightly risk scoring 5M archived customer links |
| **Streaming Inference** | `50–500 ms` | Consumers pull events from Kafka/PubSub | High-throughput continuous telemetry | Scanning 100k corporate emails/min asynchronously |
| **Edge / On-Device** | `< 5 ms` | Compiled **ONNX** / TorchScript / quantized binary | No network dependency / strict privacy | Browser extension checking URLs locally before page load |

> **Scalability Catch on Case Study 168 (`KNeighborsClassifier`)**: Brute-force KNN computes distances against all stored training rows at prediction time ($O(N \cdot d)$). At $N = 800$ rows, it finishes in microseconds; if bank training history scales to **10,000,000 URLs**, replace KNN with `LightGBM` / `LogisticRegression` or use **Approximate Nearest Neighbors (FAISS / HNSW)**!

### Batch Chunked Inference Pattern (Scoring 5 Million Historical URLs Without OOM)
When running nightly **Batch Inference** on millions of archived URLs, never load the entire CSV into RAM at once—stream chunks and share the model read-only via `mmap_mode="r"`:
```python
import joblib, pandas as pd

FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
model = joblib.load("models/phishing_voting_ensemble.joblib", mmap_mode="r")

first_chunk = True
for chunk in pd.read_csv("data/archived_email_urls.csv", chunksize=50_000):
    X_batch = chunk[FEATURE_COLS]
    chunk["phishing_prob"] = model.predict_proba(X_batch)[:, 1]
    chunk["pred_label"] = (chunk["phishing_prob"] >= 0.5).astype(int)
    chunk.to_csv(
        "data/scored_archived_urls.csv",
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
    )
    first_chunk = False
```

---

## 6. Post-Launch Monitoring: Data Drift, Concept Drift & MLOps (Géron Ch. 2, pp. 102–103)

> *"Models rot over time!"* — Simply deploying a `0.99` F1 model and walking away guarantees silent degradation within months.

### Three Distinct Types of Production Drift

| Drift Type | Mathematical Shift | Plain-English Meaning | Phishing Case Study Example |
| :--- | :--- | :--- | :--- |
| **Data Drift (Covariate Shift)** | $P(X)$ changes, $P(y \mid X)$ stays same | Incoming input feature values shift away from training distribution | Marketing teams adopt 120-char legitimate links with long UTM tracking codes |
| **Prior / Label Drift** | $P(y)$ changes | Base class rate changes in the real world | Tax-season phishing campaign doubles phishing traffic from 2% to 10% |
| **Concept Drift** | **$P(y \mid X)$ changes!** | **The meaning of features changes!** Same inputs now map to different labels | Attackers compromise aged `.edu` domains (`domain_age_days=4000`) or use `bit.ly` shorteners—making old thresholds miss attacks! |

---

### Quantitative Drift Detection Methods (With Worked Math & Python!)

#### 1. Population Stability Index (PSI) — Standard Banking/FinTech Drift Metric
Split a numeric feature (like `domain_age_days`) into $B$ fixed bins based on training quantiles, and compare training fraction $p_b$ vs. production fraction $q_b$:
$$\text{PSI} = \sum_{b=1}^{B} (q_b - p_b) \ln\left(\frac{q_b}{p_b}\right)$$
- **PSI $< 0.10$**: No significant drift (healthy!).
- **PSI $0.10\text{–}0.25$**: Moderate shift—investigate upstream traffic!
- **PSI $> 0.25$**: **Major drift—trigger retraining immediately!**

**Worked Example on `domain_age_days` across 4 age buckets**:
Suppose training distribution is $\mathbf{p}_{\text{train}} = [0.45, \; 0.25, \; 0.15, \; 0.15]$ (many young phishing domains in bucket 1 `[0–220 days]`), and 6 months later production shifts to $\mathbf{q}_{\text{prod}} = [0.20, \; 0.25, \; 0.30, \; 0.25]$ (attackers switched to compromised older domains!):
- Bucket 1: $(0.20 - 0.45) \ln(0.20 / 0.45) = (-0.25)(-0.8109) = \mathbf{0.2027}$
- Bucket 2: $(0.25 - 0.25) \ln(0.25 / 0.25) = \mathbf{0.0000}$
- Bucket 3: $(0.30 - 0.15) \ln(0.30 / 0.15) = (0.15)(0.6931) = \mathbf{0.1040}$
- Bucket 4: $(0.25 - 0.15) \ln(0.25 / 0.15) = (0.10)(0.5108) = \mathbf{0.0511}$
- **Total PSI** $= 0.2027 + 0.0000 + 0.1040 + 0.0511 = \mathbf{0.3578} > 0.25 \implies$ **SEVERE DRIFT ALERT!**

#### 2. Kolmogorov–Smirnov (KS) Two-Sample Test & Label Monitoring
```python
import numpy as np
from scipy.stats import ks_2samp

def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    p = np.clip(np.histogram(expected, bins=edges)[0] / len(expected), 1e-6, None)
    q = np.clip(np.histogram(actual, bins=edges)[0] / len(actual), 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))

# Non-parametric KS test: rejects H0 (same distribution) when p_value < 0.01
ks_stat, p_val = ks_2samp(train_domain_ages, prod_domain_ages)
```
- **Prediction Score Drift**: Even *before* delayed human analyst labels arrive, alert if daily flagged rate jumps from 2% to 20% or predicted probabilities crowd near `0.50`.
- **Ground-Truth Concept Drift Detection**: Route a random/uncertain slice of live URLs to **SOC human raters** daily, compute rolling F1/Precision/Recall, and catch silent accuracy drops (Géron Ch. 2, p. 103!).

---

### Complete MLOps Lifecycle (CI / CD / CT) & Production Testing Checklist

```text
  [Fresh Data + SOC Labels] ---> [Schema Check (Pandera)] ---> [Auto Retrain (CT)] ---> [Eval Gate: New > Old?]
                                                                                                | Yes
  [Auto-Rollback / Alert] <--- [PSI / KS / Live F1 Monitor] <--- [Shadow -> 5% Canary -> 100%] <-+
```

1. **Pre-Deploy Automated Tests (CI)**:
   - *Schema & Edge Tests*: Verify empty URLs, non-ASCII homograph URLs, WHOIS timeouts (`domain_age_days=0`), and missing columns fail safely instead of silently misclassifying.
   - *Golden Regression Suite*: Assert the trained `.joblib` passes all **8 golden test URLs** (Test 1–4 `< 0.50`, Test 5–8 `>= 0.50`) and runs `< 10 ms` per URL!

```python
# tests/test_inference.py — Automated Pre-Deployment CI Regression Suite
import time, joblib, pandas as pd

FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]

def test_golden_urls_and_latency():
    model = joblib.load("models/phishing_voting_ensemble.joblib")
    samples = pd.DataFrame([
        [39, 0, 8, 4500],   # Test 1: Chase Legit -> expect 0
        [71, 9, 15, 12],    # Test 5: Spoofed Chase Phish -> expect 1
        [66, 20, 14, 3],    # Test 6: Raw IP PayPal Phish -> expect 1
    ], columns=FEATURE_COLS)
    start = time.perf_counter()
    preds = model.predict(samples)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert list(preds) == [0, 1, 1]
    assert elapsed_ms < 50.0, f"Inference latency spike: {elapsed_ms:.1f} ms"
```

2. **Safe Rollout Strategies (CD)**:
   - **Shadow Deployment**: Challenger scores 100% of live emails silently alongside Champion (logs latency/predictions with **zero customer impact**).
   - **Canary Rollout**: Route 5% $\to$ 25% $\to$ 100% of production traffic to Challenger while watching false positives/latency, keeping instant one-click rollback!
3. **Backup & Defense-in-Depth**: Pair ML heuristics with **deterministic live blocklists** (Google Safe Browsing, PhishTank) and an allowlist of verified bank root domains.

### Production Troubleshooting Playbook ("What Breaks at 2 AM?")

| Production Symptom | Most Likely Root Cause | Immediate Fix / Prevention |
| :--- | :--- | :--- |
| **`AttributeError: Can't get attribute ...` on load** | Custom transformer defined in notebook `__main__` instead of importable module | Move custom classes to `src/features.py` & import before `joblib.load()` |
| **Predictions turn random/nonsense after deploy** | Unbundled scaler OR column order shuffled (`Training–Serving Skew`) | Embed `StandardScaler` in `Pipeline`; pass named `pd.DataFrame` with `FEATURE_COLS` |
| **Sudden spike in False Positives at 3 AM** | Upstream WHOIS API timed out and passed `-1` or `0` for `domain_age_days` | Validate inputs with `Pydantic` (`ge=0`) and fall back to cached WHOIS / blocklists |
| **PyTorch predictions change on identical inputs** | Forgot `model.eval()` in serving script so `Dropout` stays turned ON | Always call `model.eval()` + wrap inference in `with torch.no_grad():` |
| **Worker containers OOM-crash under load** | 8 Gunicorn workers each copied a 500 MB model into private RAM | Use `joblib.load(path, mmap_mode='r')` or serve one shared Triton/ONNX process |
| **Precision slowly drops over 4 months with no errors** | **Concept Drift**: Attackers switched to compromised aged domains / `bit.ly` | Track rolling SOC analyst labels, PSI alerts, and scheduled CT retraining |

---

## 7. Module IX (Part 2) Examiner Viva Questions & Model Answers

1. **Q: Why does Case Study 168 save the model with `joblib` instead of `pickle`?**  
   *A*: `joblib` is optimized for Scikit-Learn objects storing large contiguous NumPy arrays (KNN data, tree arrays, scalers), supports fast compression, and supports `mmap_mode='r'` to share memory across server worker processes.
2. **Q: What is the biggest security risk of `.pkl` and `.joblib` files?**  
   *A*: Arbitrary Code Execution (CWE-502). Deserializing executes `pickle` bytecode (`__reduce__`) that can run malicious OS commands on load. Never load untrusted `.pkl`/`.joblib` files; use `safetensors` or `weights_only=True` for DL weights and `ONNX` for portable cross-trust inference.
3. **Q: What is Training–Serving Skew, and how did Case Study 168 prevent scaler skew?**  
   *A*: Training–Serving Skew happens when live inference inputs or preprocessing diverge from training. We embedded `StandardScaler` inside `make_pipeline()` within `VotingClassifier`, so `joblib.dump` persists the exact fitted means/stds inside the ensemble, and `app.py` reuses identical feature extraction column order (`FEATURE_COLS`).
4. **Q: Why does `app.py` decorate `load_ensemble_model()` with `@st.cache_resource`?**  
   *A*: Streamlit re-executes the entire script on every widget interaction. `@st.cache_resource` loads the `.joblib` model into memory **once** and shares it across reruns and users, keeping UI responses instantaneous.
5. **Q: When would you replace Streamlit with FastAPI + Docker?**  
   *A*: When moving from an internal human analyst dashboard to automated high-throughput backend traffic (e.g., an SMTP email gateway calling `POST /predict` thousands of times per minute with Pydantic schema validation and Kubernetes autoscaling).
6. **Q: Contrast Data Drift vs. Concept Drift with an example from phishing detection.**  
   *A*: **Data Drift** shifts $P(X)$ (e.g., legitimate marketing URLs become much longer with UTM parameters). **Concept Drift** shifts $P(y \mid X)$ (attackers compromise old domains or hide behind `bit.ly` shorteners, breaking old feature-to-label patterns).
7. **Q: Why can't you detect Concept Drift purely by monitoring input feature distributions $X$?**  
   *A*: Because $P(X)$ can look completely normal while $P(y \mid X)$ changes underneath! Detecting Concept Drift requires periodic ground-truth labels (e.g., human SOC analyst reviews) to track live Precision, Recall, and F1.
8. **Q: What does a PSI score of `0.35` indicate?**  
   *A*: A Population Stability Index above `0.25` signals **severe distribution shift** between training and live production data, requiring immediate investigation and model retraining.
9. **Q: What is the difference between Shadow Deployment and a Canary Rollout?**  
   *A*: In **Shadow Deployment**, the new model runs alongside production and logs predictions without returning them to users (zero user risk). In a **Canary Rollout**, a small slice (e.g., 5%) of real traffic is served by the new model before scaling to 100%.
10. **Q: Why must Case Study 168 pair ML URL heuristics with live threat-intelligence blocklists in production?**  
    *A*: Lexical features + `domain_age_days` generalize well to zero-day suspicious URLs, **but** fail against compromised aged legitimate domains and URL shorteners—so defense-in-depth combines ML with deterministic blocklists like Google Safe Browsing and PhishTank.
