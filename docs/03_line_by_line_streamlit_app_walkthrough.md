# Line-by-Line Walkthrough (0 to 100): Streamlit Link Checker (`app.py`)

This guide provides a complete **0-to-100, line-by-line walkthrough** of every single line in [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) (Lines 1–159), along with Streamlit's internal Tornado/WebSocket execution model, caching semantics, training-serving parity guarantees, and how this prototype maps onto a real-world bank production deployment.

Every section includes:
- **Level 0 (Syntax & UI Mechanics)**: Exact Python syntax, widget signatures, and runtime behavior.
- **Level 100 (Systems Engineering & Production ML)**: Internal runtime lifecycle, serialization contracts, edge cases, and scaling architecture.

---

## 0. Streamlit Execution Architecture (Essential Before Reading Line 1)

External examiners almost always ask: *"In Flask or FastAPI you write `@app.post('/predict')`. Where is the API route or button event handler in `app.py`?"*

### 0.1 The Top-to-Bottom Rerun Model
Unlike event-driven frameworks (React + REST, Flask, Django), **Streamlit uses a declarative top-to-bottom rerun loop**:
1. When you run `streamlit run app.py`, Streamlit boots a **Tornado asynchronous HTTP + WebSocket server** (default port `8501`).
2. The browser loads a React SPA shell and immediately opens a persistent bidirectional **WebSocket** (`/_stcore/stream`).
3. Streamlit's `AppSession` spawns a dedicated Python **`ScriptRunner`** thread and executes `app.py` sequentially from **Line 1 to Line 159**.
4. Each `st.*` call emits a serialized **Protobuf delta message** over the WebSocket instructing the React frontend to mount that widget/element.
5. Whenever a user changes *any* widget (`st.selectbox`, `st.text_input`, `st.number_input`):
   - The browser sends a `BackMsg` (`WidgetStates`) packet over the WebSocket.
   - The server aborts any stale run and **re-executes the entire `app.py` script from Line 1 to Line 159** inside that session's `ScriptRunContext`, injecting the updated widget value as the return value of `st.text_input(...)` / `st.number_input(...)`.
   - React reconciles the delta tree and **updates only the changed DOM nodes** (no full page reload!).

```text
Browser (React SPA)                          Streamlit Server (Tornado + ScriptRunner)
───────────────────                          ─────────────────────────────────────────
User picks preset / types URL
   │
   ├─── WebSocket BackMsg (widget values) ──► Updates Session WidgetState
   │                                         Re-executes app.py (Line 1 -> Line 159)
   │                                           ├─ @st.cache_resource hits RAM (~0 ms!)
   │                                           ├─ extract_url_features() -> 1x4 DataFrame
   │                                           └─ voting_clf.predict_proba() -> 98.57%
   │
   ◄── WebSocket ForwardMsg (Protobuf) ───── Streams updated st.error + st.table deltas
DOM updates smoothly in place
```

### 0.2 `@st.cache_resource` vs `@st.cache_data` (Crucial Distinction)
Because `app.py` reruns from Line 1 on *every* interaction, calling `joblib.load(MODEL_PATH)` without caching would re-read and unpickle the model from disk on every keystroke/Enter press!

| Decorator | Intended Objects | Copy & Mutation Behavior | Storage Lifecycle |
| :--- | :--- | :--- | :--- |
| **`@st.cache_resource`** *(Used in `app.py`)* | Unserializable / heavy global singletons: ML models (`VotingClassifier`), DB pools, tokenizers | Returns the **exact same Python object reference** in shared process memory (zero copying!) | Created once on first call; shared across *all* reruns and *all* concurrent user sessions |
| **`@st.cache_data`** | Pure data outputs: `pd.DataFrame`, dicts, NumPy arrays, CSV loads, JSON API responses | **Deep-copies / pickles** return value on every lookup so mutating a DataFrame in one session cannot corrupt another | Stored as serialized byte snapshots keyed by function name + argument hashes |

**Level 100 Thread-Safety Note**: Since `@st.cache_resource` shares one `VotingClassifier` instance across concurrent sessions, calling `.predict()` / `.predict_proba()` (pure read-only inference) is safe; **never mutate attributes on a `@st.cache_resource` model at request time**.

---

## 1. Line-by-Line Walkthrough of `app.py` (Lines 1–159)

### Block 1 (Lines 1–6): Docstring & Core Imports

```python
1: """Streamlit Link Checker App for Case Study 168: Voting Ensemble for Phishing URL Detection."""
2: 
3: from pathlib import Path
4: import joblib
5: import pandas as pd
6: import streamlit as st
```

- **Line 1**: Module docstring stored in `__doc__`, identifying the Case Study 168 objective.
- **Line 3 (`from pathlib import Path`)**:
  - **Level 0**: Imports `Path` from Python's built-in `pathlib` module for OS-independent file paths.
  - **Level 100**: Prevents working-directory fragility—running `streamlit run "/Users/.../ML Case Study/app.py"` from `$HOME` still resolves `models/phishing_voting_ensemble.joblib` accurately when combined with `__file__`.
- **Line 4 (`import joblib`)**:
  - **Level 0**: Loads Scikit-Learn's companion serialization library (`joblib.load`).
  - **Level 100 (Why `joblib` instead of standard `pickle`?)**: Both use Python's pickle protocol under the hood, but `joblib` special-cases large contiguous NumPy arrays (such as our 800×4 training matrix inside `KNeighborsClassifier` and `StandardScaler` buffers) with faster block streaming and optional memory mapping (`mmap_mode`).
- **Line 5 (`import pandas as pd`)**:
  - **Level 0**: Used to construct a 1-row `pd.DataFrame` for prediction and display via `st.table`.
  - **Level 100 (`feature_names_in_` contract)**: Because `voting_clf.fit(X_train, y_train)` in our notebook trained on a `pd.DataFrame`, Scikit-Learn 1.6+ stores `feature_names_in_ = array(['url_length', 'digit_count', 'special_char_count', 'domain_age_days'])`. Passing a bare NumPy array at inference triggers `UserWarning: X does not have valid feature names`; passing a DataFrame with matching column names enforces strict column ordering and zero warnings.
- **Line 6 (`import streamlit as st`)**: Imports Streamlit under its standard alias `st`.

---

### Block 2 (Lines 8–12): Page Configuration & Strict Ordering Rule

```python
 8: st.set_page_config(
 9:     page_title="Phishing URL Detector — Case Study 168",
10:     page_icon="🛡️",
11:     layout="centered",
12: )
```

- **Lines 8–12 (`st.set_page_config(...)`)**:
  - **Level 0**: Configures the browser `<title>` (`"Phishing URL Detector — Case Study 168"`), tab favicon (`"🛡️"`), and page layout width (`"centered"`).
  - **Level 100 (Two Hard Streamlit Rules)**:
    1. **Must be the very first `st.*` command executed**: Calling `st.title()` or even `st.sidebar` before `st.set_page_config()` raises `StreamlitSetPageConfigMustBeFirstCommandError` because page-level viewport settings must precede any emitted DOM delta.
    2. **Can only be called once per page**: Placing it inside a conditional branch or calling it twice raises `StreamlitAPIException`.
  - **Why `layout="centered"` instead of `"wide"`?** Centered mode caps body width at ~730px, preventing a 4-column `st.table` and single URL input bar from stretching awkwardly across 4K displays.

---

### Block 3 (Lines 14–15): Absolute Path Resolution & Feature Schema Contract

```python
14: MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_voting_ensemble.joblib"
15: FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
```

- **Line 14 (`MODEL_PATH`)**:
  - **Level 0**:
    - `__file__`: Built-in dunder variable holding the path of `app.py`.
    - `.resolve()`: Converts relative segments (`..`, `.`) and symlinks into a canonical absolute `Path`.
    - `.parent`: Evaluates to the project root folder (`/Users/danishshaikh1423/ML Case Study`).
    - `/ "models" / "phishing_voting_ensemble.joblib"`: Uses `Path.__truediv__` operator overloading to join segments safely across macOS/Linux/Windows.
- **Line 15 (`FEATURE_COLS`)**:
  - **Level 100 (Schema Contract)**: Duplicates the exact feature order from Cell 5 of [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb). In production ML, swapping two columns (e.g. putting `domain_age_days` first) would feed domain age into `StandardScaler`'s `url_length` slot—silently corrupting predictions.

---

### Block 4 (Lines 18–20): Resource Caching the Ensemble

```python
18: @st.cache_resource
19: def load_ensemble_model():
20:     return joblib.load(MODEL_PATH)
```

- **Line 18 (`@st.cache_resource`)**: Decorator wrapping `load_ensemble_model` so `joblib.load(MODEL_PATH)` executes **exactly once** per server lifecycle.
- **Lines 19–20**: Deserializes [models/phishing_voting_ensemble.joblib](file:///Users/danishshaikh1423/ML%20Case%20Study/models/phishing_voting_ensemble.joblib) into RAM, returning the fitted `VotingClassifier` containing `lr` (`Pipeline(StandardScaler, LogisticRegression)`), `dt` (`DecisionTreeClassifier`), and `knn` (`Pipeline(StandardScaler, KNeighborsClassifier)`).
- **Level 100 (Cache Invalidation Gotcha)**: Because `load_ensemble_model()` takes zero arguments, if you retrain and overwrite `phishing_voting_ensemble.joblib` on disk while `streamlit run app.py` is already running, Streamlit will keep serving the cached RAM model until you press `C` (clear cache) or pass `model_mtime = MODEL_PATH.stat().st_mtime` as a cache key parameter!

---

### Block 5 (Lines 23–34): Feature Extraction & Training-Serving Parity

```python
23: def extract_url_features(url: str, domain_age_days: int) -> pd.DataFrame:
24:     return pd.DataFrame(
25:         [
26:             {
27:                 "url_length": len(url),
28:                 "digit_count": sum(ch.isdigit() for ch in url),
29:                 "special_char_count": sum(not ch.isalnum() for ch in url),
30:                 "domain_age_days": int(domain_age_days),
31:             }
32:         ],
33:         columns=FEATURE_COLS,
34:     )
```

- **Line 23**: Type-annotated pure function taking raw user inputs `(url, domain_age_days)` and returning a 1-row `pd.DataFrame`.
- **Lines 24–33**: Builds a 1-element list of dicts `[{...}]` and enforces column order via `columns=FEATURE_COLS`.
- **Line 27 (`"url_length": len(url)`)**: Matches Pandas `df["url"].str.len()` 1-to-1 ($O(1)$ CPython string length).
- **Line 28 (`"digit_count": sum(ch.isdigit() for ch in url)`)**:
  - **Level 0**: Generator expression yielding `True` (`1`) or `False` (`0`) for each character `ch` in `url`, summed without allocating an intermediate list.
  - **Level 100 (Parity Check & Unicode Edge Case)**: For all ASCII URLs (verified across all 1,000 rows of `data/phishing_urls.csv` and all 8 test URLs), `sum(ch.isdigit() ...)` matches `str.count(r"\d")` 100%. Note for advanced viva questions: in Python, Unicode superscripts like `'²'.isdigit()` return `True`, whereas `'0' <= ch <= '9'` or `re.findall(r"[0-9]", url)` strictly matches ASCII digits.
- **Line 29 (`"special_char_count": sum(not ch.isalnum() for ch in url)`)**:
  - **Level 0**: `ch.isalnum()` returns `True` iff `ch` is alphabetic or numeric. Negating it (`not ch.isalnum()`) counts `:`, `/`, `.`, `-`, `_`, `?`, `=`, `&`, `@`, `%`, `+`, `#`, etc.
  - **Level 100 (Why exact parity with `[^a-zA-Z0-9]` matters)**: Notice underscore `_` is NOT alphanumeric (`'_'.isalnum() == False`) and is NOT in `[a-zA-Z0-9]`, so both training and serving count `_` identically (e.g., `cmd=_login` adds `1` in both `generate_dataset.py` and `app.py`).
  - **Subtle IDN / Homograph Note (Level 100)**: If someone pastes a non-ASCII Cyrillic domain (`аррӏе.com`), `ch.isalnum()` returns `True` for Cyrillic letters, whereas `[^a-zA-Z0-9]` in ASCII regex would count them as non-ASCII special chars! In production, URLs should first be IDNA/Punycode-normalized (`url.encode("idna")`) or checked with an explicit `[a-zA-Z0-9]` ASCII check (`not (ch.isascii() and ch.isalnum())`).
- **Line 30 (`"domain_age_days": int(domain_age_days)`)**: Explicit `int` cast matching training `int64` dtype.

---

### Block 6 (Lines 37–46): Header, Defensive Guardrail & Model Loading

```python
37: st.title("🛡️ Bank Email Phishing URL Detector")
38: st.caption(
39:     "Case Study 168 — Soft Voting Ensemble (`LogisticRegression` + `DecisionTreeClassifier` + `KNeighborsClassifier`)"
40: )
41: 
42: if not MODEL_PATH.exists():
43:     st.error(f"Trained model not found at `{MODEL_PATH}`. Run `phishing_url_detection.ipynb` first.")
44:     st.stop()
45: 
46: model = load_ensemble_model()
```

- **Lines 37–40**: Renders main `<h1>` heading and muted caption summarizing the 3-classifier soft voting architecture.
- **Lines 42–44 (`if not MODEL_PATH.exists(): ... st.stop()`)**:
  - **Level 0**: Checks if the `.joblib` file exists on disk before calling `joblib.load`. If missing, prints a red alert banner (`st.error`) and terminates script execution cleanly via `st.stop()`.
  - **Level 100**: Prevents leaking raw Python stack traces (`FileNotFoundError`) onto a user-facing web page—good defensive UI engineering.
- **Line 46**: Retrieves the cached `VotingClassifier` into local variable `model` in microseconds on every rerun.

---

### Block 7 (Lines 48–71): Examiner Preset Dictionary (`SAMPLE_URLS`)

```python
48: # Optional preset selector in sidebar for quick examiner demo of the 8 test URLs
49: SAMPLE_URLS = {
50:     "Custom URL (type below)": ("https://www.chase.com/personal/checking", 4500),
51:     "Test 1 — Chase Legit": ("https://www.chase.com/personal/checking", 4500),
52:     "Test 2 — PayPal Legit": ("https://www.paypal.com/us/home", 8200),
53:     "Test 3 — HDFC Legit": ("https://online.hdfcbank.com/login", 5100),
54:     "Test 4 — SBI Legit": ("https://www.sbi.co.in/web/personal-banking", 6200),
55:     "Test 5 — Spoofed Chase Domain": (
56:         "http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth",
57:         12,
58:     ),
59:     "Test 6 — Raw IP PayPal Phish": (
60:         "http://192.168.44.19/paypal/webscr/cmd=_login?id=482910&token=991x",
61:         3,
62:     ),
63:     "Test 7 — Multi-Subdomain SBI Phish": (
64:         "https://sbi.com.kyc-confirm-419.top/portal/kyc/update-details?ref=77211&auth=1",
65:         18,
66:     ),
67:     "Test 8 — HDFC Card Unlock Phish": (
68:         "http://hdfc-unlock-card-305.info/auth/confirm-identity?session=551029&redirect=true",
69:         27,
70:     ),
71: }
```

- **Lines 49–71**: Dictionary mapping 9 human-readable labels to `(url, domain_age_days)` tuples—allowing instant 1-click verification of all **8 Test Table URLs** (Tests 1–4 Legitimate, Tests 5–8 Phishing across hyphenated brand spoof, raw IPv4, multi-subdomain spoof, and card-unlock phishing) plus a `"Custom URL (type below)"` default.

---

### Block 8 (Lines 73–84): Collapsible Sidebar & Production Security Warning

```python
73: with st.sidebar:
74:     st.header("Quick Demo Presets")
75:     selected_preset = st.selectbox("Load a sample test case:", list(SAMPLE_URLS.keys()))
76:     preset_url, preset_age = SAMPLE_URLS[selected_preset]
77:     st.markdown("---")
78:     st.markdown(
79:         "**Production Security Note**\n\n"
80:         "URL lexical features and domain age are heuristics. "
81:         "In production, **combine this model with live blocklists** "
82:         "(e.g., Google Safe Browsing, PhishTank, and internal SOC feeds) "
83:         "to catch compromised legitimate domains and zero-day shorteners."
84:     )
```

- **Line 73 (`with st.sidebar:`)**: Context manager routing all indented `st.*` calls into Streamlit's collapsible left sidebar drawer instead of the main column.
- **Line 74**: Renders `<h2>` sidebar header.
- **Line 75 (`st.selectbox(...)`)**:
  - **Level 0**: Renders a dropdown populated with `list(SAMPLE_URLS.keys())` and returns the currently selected key string.
- **Line 76 (`preset_url, preset_age = SAMPLE_URLS[selected_preset]`)**: Tuple unpacking extracts the selected URL string and integer age into local variables.
- **Lines 77–84**: Horizontal divider (`---`) followed by Markdown security guidance explicitly highlighting live blocklists (Google Safe Browsing, PhishTank, SOC feeds) to address Case Study 168's required caveat.

---

### Block 9 (Lines 86–101): Responsive Two-Column User Input Controls

```python
 86: col1, col2 = st.columns([3, 1])
 87: with col1:
 88:     url_input = st.text_input(
 89:         "Paste suspicious URL here:",
 90:         value=preset_url,
 91:         placeholder="https://example.com/login",
 92:     )
 93: with col2:
 94:     domain_age_input = st.number_input(
 95:         "Domain age (days)",
 96:         min_value=0,
 97:         max_value=15000,
 98:         value=preset_age,
 99:         step=1,
100:         help="Simulated WHOIS domain age in days (newer domains are higher risk).",
101:     )
```

- **Line 86 (`st.columns([3, 1])`)**: Creates two side-by-side layout containers with a `3:1` relative width split (75% for the long URL string, 25% for the 1–5 digit age integer).
- **Lines 88–92 (`st.text_input(...)`)**:
  - Satisfies the problem statement requirement: *"Use `st.text_input` for the URL"*.
  - `value=preset_url`: Pre-populates the text box with the selected preset (or updates it whenever `selected_preset` changes!).
  - **Level 100 (Streamlit Widget State Mechanics)**: Because `st.text_input` has no fixed `key=` override while `value=preset_url` changes when the dropdown changes, Streamlit resets the input widget cleanly whenever a new preset is picked—while still letting the user overwrite the text field manually at any time! (Note: if a custom URL is typed and `Enter` is pressed while `selected_preset` remains unchanged, `url_input` returns the user's typed text rather than reverting to `preset_url`, because Streamlit preserves widget state when arguments stay identical.)
- **Lines 94–101 (`st.number_input(...)`)**:
  - Bounds integer domain age to `[0, 15000]` days (~41 years) with `step=1` (ensuring Streamlit treats the return type as `int`, not `float`!).
  - `help="..."` attaches an interactive `?` tooltip icon explaining WHOIS age.
  - **Level 100 (Why manual/simulated WHOIS age instead of live network lookup?)**: Live WHOIS/RDAP queries frequently fail behind corporate firewalls, hit registrar rate limits, or fail offline during viva demos, and privacy-redacted TLDs hide creation dates. Keeping age explicit makes the app 100% deterministic, sub-millisecond, and verifiable offline.

---

### Block 10 (Lines 103–122): Input Guard, Ensemble Inference & Verdict Banner

```python
103: if url_input.strip():
104:     clean_url = url_input.strip()
105:     features_df = extract_url_features(clean_url, domain_age_input)
106: 
107:     pred = int(model.predict(features_df)[0])
108:     probs = model.predict_proba(features_df)[0]
109:     phish_prob = float(probs[1])
110:     legit_prob = float(probs[0])
111: 
112:     st.subheader("Verdict")
113:     if pred == 1:
114:         st.error(
115:             f"🚨 **PHISHING DETECTED** — Flagged as suspicious "
116:             f"(Ensemble phishing probability: **{phish_prob:.1%}**)"
117:         )
118:     else:
119:         st.success(
120:             f"✅ **LEGITIMATE URL** — Appears safe based on URL structure & domain age "
121:             f"(Ensemble legitimate probability: **{legit_prob:.1%}**)"
122:         )
```

- **Line 103 (`if url_input.strip():`)**: Guards against empty inputs (`""`) or whitespace-only strings (`"   "`), which evaluate falsy after `.strip()`.
- **Line 104 (`clean_url = url_input.strip()`)**: Strips accidental leading/trailing spaces/newlines from email copy-paste—critical so trailing spaces don't artificially inflate `url_length` and `special_char_count`!
- **Line 105**: Calls `extract_url_features(clean_url, domain_age_input)` -> returns a `1 × 4` DataFrame.
- **Line 107 (`pred = int(model.predict(features_df)[0])`)**:
  - `model.predict(features_df)` returns a 1D NumPy array of shape `(1,)`, e.g., `array([1])`. Indexing `[0]` and casting `int(...)` yields Python `0` or `1`.
- **Lines 108–110**:
  - `model.predict_proba(features_df)` returns a 2D NumPy array of shape `(1, 2)` representing `[[P(y=0), P(y=1)]]`.
  - Indexing `[0]` extracts `[P(0), P(1)]`; `probs[1]` is phishing probability, `probs[0] = 1 - probs[1]` is legitimate probability. Casting to `float(...)` ensures clean native Python floats.
- **Lines 112–122**:
  - Satisfies the requirement: *"`st.error` or `st.success` for the verdict"*.
  - `phish_prob:.1%` multiplies by 100 and formats to 1 decimal place with `%` (e.g., `0.985731` -> `98.6%`).

---

### Block 11 (Lines 124–125): Extracted Features Table

```python
124:     st.subheader("Extracted URL Features")
125:     st.table(features_df)
```

- **Line 125 (`st.table(features_df)`)**:
  - Satisfies the requirement: *"`st.table` for the extracted features"*.
  - **Level 100 (`st.table` vs `st.dataframe`)**:
    - `st.table()` renders a **static HTML `<table>`** displaying every row and column immediately in full without interactive scrolling or sorting—ideal for a 1-row feature summary and small 4-row vote table.
    - `st.dataframe()` renders an **Apache Arrow–backed virtualized canvas** with column sorting, search, resizing, and scrolling—better for 1,000+ rows, unnecessary overhead for 1 row.

---

### Block 12 (Lines 127–152): Per-Estimator Soft Voting Breakdown Table

```python
127:     st.subheader("Soft Voting Breakdown (Individual Estimators)")
128:     estimator_labels = {
129:         "lr": "Logistic Regression",
130:         "dt": "Decision Tree",
131:         "knn": "K-Nearest Neighbors (k=7)",
132:     }
133:     vote_rows = []
134:     for key, label in estimator_labels.items():
135:         est = model.named_estimators_[key]
136:         est_prob = float(est.predict_proba(features_df)[0][1])
137:         est_pred = "Phishing" if est_prob >= 0.5 else "Legitimate"
138:         vote_rows.append(
139:             {
140:                 "Classifier": label,
141:                 "Phishing Probability": f"{est_prob:.2%}",
142:                 "Individual Verdict": est_pred,
143:             }
144:         )
145:     vote_rows.append(
146:         {
147:             "Classifier": "Soft Voting Ensemble (Average)",
148:             "Phishing Probability": f"{phish_prob:.2%}",
149:             "Individual Verdict": "Phishing" if pred == 1 else "Legitimate",
150:         }
151:     )
152:     st.table(pd.DataFrame(vote_rows))
```

- **Lines 128–132**: Dictionary mapping internal `VotingClassifier` estimator keys (`"lr"`, `"dt"`, `"knn"` defined in Cell 11 of the notebook) to readable UI labels.
- **Line 135 (`est = model.named_estimators_[key]`)**:
  - **Level 0**: Looks up the fitted sub-estimator inside `VotingClassifier.named_estimators_` (a `sklearn.utils.Bunch` dictionary-like attribute created during `.fit()`).
  - **Level 100 (Why this works seamlessly without extra scaling code)**: For `"lr"` and `"knn"`, `est` is the entire **fitted `Pipeline` (`StandardScaler` + classifier)**! Calling `est.predict_proba(features_df)` automatically applies the training-set z-score transformation before running Logistic Regression or 7-NN—zero risk of passing unscaled features!
- **Lines 136–137**: Extracts each base model's individual phishing probability (`[0][1]`) and thresholded verdict (`>= 0.5`).
- **Lines 138–152**: Appends all 3 base classifiers plus the `"Soft Voting Ensemble (Average)"` summary row (formatted to 2 decimals via `:.2%`, e.g., `98.57%`) and renders everything in a static `st.table(...)`.

---

### Block 13 (Lines 154–159): Live Blocklists Reminder & Empty-Input Fallback

```python
154:     st.info(
155:         "ℹ️ **Note:** URL features should be combined with **live blocklists** "
156:         "(e.g., Google Safe Browsing / PhishTank) before allowing or blocking customer email links."
157:     )
158: else:
159:     st.warning("Enter or paste a URL above to analyze it.")
```

- **Lines 154–157 (`st.info(...)`)**: Displays a blue informational callout directly beneath the prediction tables reinforcing the mandatory production safeguard from the Case Study 168 Outcomes.
- **Lines 158–159 (`else: st.warning(...)`)**: Handles the edge case where the user clears the text box (`url_input.strip() == ""`), displaying a friendly yellow prompt instead of crashing or showing stale predictions.

---

## 2. Deployment Architecture: Streamlit Prototype vs. Bank Production Service

If an examiner asks *"How would you take `app.py` from a classroom demo to serving 50 million customer bank emails per day?"*, walk through this exact architectural evolution:

| Dimension | Current Streamlit App (`app.py`) | Production Bank Email Gateway (FastAPI + Docker) |
| :--- | :--- | :--- |
| **Primary User** | Human SOC analyst / examiner testing one URL interactively | Automated SMTP/MTA mail filter API inspecting every link asynchronously |
| **Serving Protocol** | Tornado HTTP + WebSocket UI reruns (`8501`) | REST/gRPC microservice (`FastAPI` + `Uvicorn`/`Gunicorn` workers) with Pydantic schema validation |
| **Packaging** | Local `.venv` + `streamlit run app.py` | Multi-stage **Docker** container pinned via `requirements.txt` / lockfile, deployed on Kubernetes with HPA autoscaling |
| **Domain Age Source** | Manual `st.number_input` (`0..15000`) | Async **RDAP/WHOIS microservice** cached in **Redis** (TTL 24h) querying only the apex `eTLD+1` (never leaking query PII!) |
| **Blocklist Integration** | UI advisory (`st.sidebar` & `st.info`) | Tier-1 parallel lookup against **Google Safe Browsing**, **PhishTank**, **URLhaus**, and internal SOC Redis Bloom filters |
| **Latency & KNN Scaling** | Microseconds on 800 training rows | Replace brute-force KNN ($O(N \cdot d)$) with parametric/tree models (`LightGBM`, calibrated `LogisticRegression`) or **FAISS/HNSW** approximate NN |
| **Monitoring** | Visual inspection of `st.table` | **Prometheus + Grafana** tracking p99 latency, prediction score drift (PSI), false-positive tickets, and weekly retraining |

### Example Production FastAPI Counterpart (Conceptual)
```python
# In production, the exact same extract_url_features() + loaded joblib model sits behind FastAPI:
from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl

app = FastAPI()
model = joblib.load("models/phishing_voting_ensemble.joblib")

class UrlCheckRequest(BaseModel):
    url: HttpUrl
    domain_age_days: int

@app.post("/v1/predict")
def predict_url(req: UrlCheckRequest):
    feats = extract_url_features(str(req.url), req.domain_age_days)
    phish_prob = float(model.predict_proba(feats)[0][1])
    return {"is_phishing": phish_prob >= 0.5, "phishing_probability": phish_prob}
```
Notice how clean separation of `extract_url_features()` and serialized `VotingClassifier` pipelines allows the exact same ML artifact to move straight from [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) into containerized production!
