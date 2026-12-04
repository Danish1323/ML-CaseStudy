# Line-by-Line Walkthrough (0 to 100): Dataset Generation & Training Notebook

This reference dissects **every single line** of [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py) (Lines 1–198) and **every single cell and line** of [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) (Cells 0–15).

Every code block includes two explicit layers of mastery:
- **Level 0 (Python & Library Fundamentals)**: Exact syntax, data types, shapes, and method signatures.
- **Level 100 (Statistical, Mathematical & Production ML Mastery)**: Underlying math, algorithmic mechanics, leakage guarantees, and external-examiner rationale.

---

# Part 1: Line-by-Line Walkthrough of `generate_dataset.py` (Lines 1–198)

## Block 1 (Lines 1–7): Module Docstring, Imports & Seed Constant

```python
1: """Generate a reproducible synthetic dataset of 1,000 URLs for Case Study 168."""
2: 
3: from pathlib import Path
4: import numpy as np
5: import pandas as pd
6: 
7: RANDOM_SEED = 42
```

### Line-by-Line Breakdown
- **Line 1**: Module-level docstring (`__doc__`) documenting the script's exact purpose.
- **Line 3 (`from pathlib import Path`)**: Imports Python's object-oriented filesystem path class (`pathlib`, standard library since Python 3.4).
  - **Level 0**: `Path` represents directory/file paths cleanly without fragile string concatenation (`"data/" + "phishing_urls.csv"`).
  - **Level 100**: Cross-platform path separators (`/` on POSIX vs `\` on Windows) are handled automatically, and `Path(__file__).resolve().parent` guarantees the output lands in the repository's `data/` folder even if someone invokes `python "/abs/path/generate_dataset.py"` from another working directory.
- **Line 4 (`import numpy as np`)**: Imports NumPy under the universal alias `np` for fast C-backed random number generation.
- **Line 5 (`import pandas as pd`)**: Imports Pandas under the universal alias `pd` for tabular `DataFrame` construction, row shuffling, vectorized string regex operations, and CSV export.
- **Line 7 (`RANDOM_SEED = 42`)**: Uppercase module constant (PEP 8 naming convention for constants) defining the deterministic seed.
  - **Level 100**: Fixing `RANDOM_SEED = 42` ensures **bit-for-bit reproducibility**: running `generate_dataset.py` on macOS, Linux, or Windows yields the exact same 1,000 URLs, domain ages, and shuffled row indices (`data/phishing_urls.csv`).

---

## Block 2 (Lines 10–13): Function Definition & Isolated NumPy Generator

```python
10: def generate_dataset(n_samples: int = 1000, seed: int = RANDOM_SEED) -> pd.DataFrame:
11:     rng = np.random.default_rng(seed)
12:     n_per_class = n_samples // 2
```

### Line-by-Line Breakdown
- **Line 10**: Defines `generate_dataset` with Python **type annotations** (`n_samples: int = 1000`, `seed: int = RANDOM_SEED`, return type `-> pd.DataFrame`) and default arguments.
  - **Level 0**: Calling `generate_dataset()` with zero arguments produces 1,000 rows using seed `42`; calling `generate_dataset(2000, seed=7)` cleanly overrides both.
- **Line 11 (`rng = np.random.default_rng(seed)`)**: Instantiates NumPy's modern `Generator` object.
  - **Level 100 (Why `default_rng` over legacy `np.random.seed(42)`?)**:
    1. **Algorithmic quality**: `default_rng()` uses **PCG64** (Permuted Congruential Generator), which has superior statistical independence and period ($2^{128}$) compared to the legacy Mersenne Twister (`MT19937`).
    2. **State isolation**: Legacy `np.random.seed(42)` mutates a *global* singleton RNG state—if any third-party library also draws from `np.random`, reproducibility silently breaks. Passing a local `rng` instance isolates random draws strictly inside `generate_dataset()`.
- **Line 12 (`n_per_class = n_samples // 2`)**: Floor (integer) division (`1000 // 2 = 500`), guaranteeing `n_per_class` is an `int` (whereas `/` produces `500.0`, a `float` that raises `TypeError` inside `range()`).

---

## Block 3 (Lines 14–91): Legitimate & Phishing Component Vocabularies

```python
14:     legit_domains = ["chase.com", "bankofamerica.com", ..., "coinbase.com"]  # 20 items (Lines 14–35)
37:     legit_paths = ["/", "/login", "/personal/checking", ..., "/privacy-policy"]  # 15 items (Lines 37–53)
55:     phish_brands = ["chase", "paypal", "hdfc", ..., "visa"]  # 12 items (Lines 55–68)
69:     phish_actions = ["verify", "secure-login", ..., "signin-check"]  # 10 items (Lines 69–80)
81:     phish_tlds = [".xyz", ".top", ".info", ".tk", ".club", ".online", ".site", ".net", ".biz"]  # 9 items
82:     phish_paths = ["login.php", "verify-account", ..., "card/reactivate"]  # 8 items (Lines 82–91)
93:     records = []
```

### Line-by-Line Breakdown
- **Lines 14–35 (`legit_domains`)**: 20 authentic global and Indian banking/payment domains (`chase.com`, `bankofamerica.com`, `wellsfargo.com`, `citibank.com`, `hdfcbank.com`, `icicibank.com`, `sbi.co.in`, `axisbank.com`, `paypal.com`, `stripe.com`, `visa.com`, `mastercard.com`, `capitalone.com`, `hsbc.com`, `barclays.co.uk`, `americanexpress.com`, `fidelity.com`, `vanguard.com`, `schwab.com`, `coinbase.com`).
- **Lines 37–53 (`legit_paths`)**: 15 realistic banking/corporate navigation routes (e.g., `/personal/checking`, `/loans/home-mortgage`, `/investments/retirement`, `/privacy-policy`).
- **Lines 55–80 (`phish_brands`, `phish_actions`)**: 12 high-value targeted brands paired with 10 urgency/social-engineering tokens (`verify`, `kyc-confirm`, `unlock-card`, `suspend-notice`).
- **Line 81 (`phish_tlds`)**: 9 top-level domains frequently abused in phishing campaigns because of low registration cost or weak abuse takedown (`.xyz`, `.top`, `.info`, `.tk`, `.club`, `.online`, `.site`, `.net`, `.biz`).
- **Lines 82–91 (`phish_paths`)**: 8 credential-harvesting paths (`login.php`, `webscr/cmd=_login`, `kyc/update-details`, etc.).
- **Line 93 (`records = []`)**: Accumulator Python list that will hold 1,000 dictionaries (one dict per URL row) before a single O(N) `pd.DataFrame(records)` conversion.
  - **Level 100**: Building a list of dicts and converting once via `pd.DataFrame(records)` is dramatically faster ($O(N)$) than calling `pd.concat` inside a loop ($O(N^2)$ memory reallocations).

---

## Block 4 (Lines 95–125): Generating Legitimate URLs (`is_phishing = 0`)

```python
 95:     # 1. Legitimate URLs (label = 0)
 96:     for _ in range(n_per_class):
 97:         scheme = "https://" if rng.random() > 0.05 else "http://"
 98:         sub = "www." if rng.random() > 0.35 else rng.choice(["online.", "portal.", "my.", ""])
 99:         domain = rng.choice(legit_domains)
100:         path = rng.choice(legit_paths)
101: 
102:         # Occasional realistic query or numeric tracking IDs on legitimate URLs (creates realistic overlap!)
103:         extra = ""
104:         r = rng.random()
105:         if r < 0.16:
106:             extra = f"?page={rng.integers(1, 25)}"
107:         elif r < 0.28:
108:             extra = f"/article-{rng.integers(2020, 2027)}"
109:         elif r < 0.42:
110:             # Long legitimate marketing/banking deep-links with tracking params & numbers
111:             extra = (
112:                 f"/offers/card-benefits-{rng.integers(100, 999)}"
113:                 f"?utm_campaign=spring_{rng.integers(2024, 2027)}&ref_id={rng.integers(10000, 999999)}&lang=en_US"
114:             )
115: 
116:         url = f"{scheme}{sub}{domain}{path}{extra}"
117: 
118:         # Most legitimate banking domains are well-established, ~15% newer subdomains/partner portals
119:         if rng.random() < 0.15:
120:             domain_age_days = int(rng.integers(25, 260))
121:         else:
122:             domain_age_days = int(rng.integers(380, 9500))
123: 
124:         records.append({"url": url, "domain_age_days": domain_age_days, "is_phishing": 0})
```

### Line-by-Line Breakdown
- **Line 96**: Loops `n_per_class = 500` times; `_` is Python's idiomatic throwaway loop variable when the iteration counter is not needed inside the loop body.
- **Line 97**: `rng.random()` returns a uniform float in the half-open interval $[0.0, 1.0)$. `> 0.05` evaluates `True` 95% of the time (`"https://"`), leaving **5% legitimate `http://` links** (simulating legacy redirects or misconfigured pages).
- **Line 98**: `rng.random() > 0.35` selects `"www."` 65% of the time; otherwise `rng.choice(...)` picks uniformly among `"online."`, `"portal."`, `"my."`, or `""` (bare apex domain), each at $35\% / 4 = 8.75\%$.
- **Lines 99–100**: Samples one domain uniformly from the 20 `legit_domains` and one path uniformly from the 15 `legit_paths`.
- **Lines 103–114 (`extra` query/suffix noise)**: Draws a single uniform float `r = rng.random()` so the `if/elif/elif` branches partition $[0.0, 1.0)$ into **mutually exclusive probability intervals**:
  - `r < 0.16` (**16%**): `?page=1..24` (note: `rng.integers(low, high)` is half-open `[low, high)`, so `high=25` produces max `24`!).
  - `0.16 <= r < 0.28` (**12%**): `/article-2020..2026`.
  - `0.28 <= r < 0.42` (**14%**): Long banking marketing deep-links (`/offers/card-benefits-XXX?utm_campaign=spring_YYYY&ref_id=ZZZZZZ&lang=en_US`). This pushes legitimate `url_length` up to **`124`**, `digit_count` up to **`13`**, and `special_char_count` up to **`23`**!
  - `r >= 0.42` (**58%**): `extra = ""` (clean URL).
- **Line 116**: Python f-string (`f"..."`) concatenating all five URL segments.
- **Lines 119–122 (`domain_age_days`)**:
  - **15%** (`rng.random() < 0.15`): Younger partner/campaign domains in `[25, 259]` days (creating realistic overlap with phishing ages!).
  - **85%**: Established domains in `[380, 9499]` days (~1 to 26 years).
  - **Level 0 (`int(...)`)**: Explicitly converts NumPy's `np.int64` scalar to a native Python `int` for clean serialization.
- **Line 124**: Appends dictionary `{"url": url, "domain_age_days": domain_age_days, "is_phishing": 0}` to `records`.

---

## Block 5 (Lines 126–167): Generating Phishing URLs (`is_phishing = 1`)

```python
126:     # 2. Phishing URLs (label = 1)
127:     for _ in range(n_samples - n_per_class):
128:         scheme = "http://" if rng.random() < 0.65 else "https://"
129:         brand = rng.choice(phish_brands)
130:         action = rng.choice(phish_actions)
131:         tld = rng.choice(phish_tlds)
132:         path = rng.choice(phish_paths)
133: 
134:         pattern_roll = rng.random()
135:         if pattern_roll < 0.18:
136:             # IP-based phishing URL
137:             ip = ".".join(str(int(x)) for x in rng.integers(11, 245, size=4))
138:             url = (
139:                 f"{scheme}{ip}/{brand}/{path}"
140:                 f"?id={rng.integers(10000, 999999)}&token={rng.integers(1000, 9999)}x"
141:             )
142:         elif pattern_roll < 0.55:
143:             # Brand impersonation with hyphens + long query parameters
144:             num1 = rng.integers(10, 9999)
145:             num2 = rng.integers(100000, 999999)
146:             url = (
147:                 f"{scheme}{brand}-{action}-{num1}{tld}/{path}"
148:                 f"?session={num2}&redirect=true&user=@verify_{rng.integers(10, 99)}"
149:             )
150:         elif pattern_roll < 0.82:
151:             # Deceptive multi-subdomain spoofing
152:             url = (
153:                 f"{scheme}{brand}.com.{action}-{rng.integers(100, 999)}{tld}"
154:                 f"/portal/{path}?ref={rng.integers(10000, 99999)}&auth=1"
155:             )
156:         else:
157:             # Short / stealthy phishing URL (harder edge case: compact length, fewer digits)
158:             url = f"{scheme}{brand}-auth{tld}/go?u={rng.integers(10, 999)}"
159: 
160:         # Phishing domains are typically newly registered, ~14% compromised older domains
161:         if rng.random() < 0.14:
162:             domain_age_days = int(rng.integers(240, 2400))
163:         else:
164:             domain_age_days = int(rng.integers(1, 220))
165: 
166:         records.append({"url": url, "domain_age_days": domain_age_days, "is_phishing": 1})
```

### Line-by-Line Breakdown
- **Line 127 (`n_samples - n_per_class`)**: Defensive arithmetic (`1000 - 500 = 500`, and if `n_samples` were odd like `1001`, total rows still equals `n_samples`).
- **Line 128**: **65% `http://`** vs **35% `https://`** — reflects modern phishing reality where ~35%+ of phishing kits obtain free automated Let's Encrypt TLS certificates so the browser padlock icon tricks victims!
- **Lines 134–158 (`pattern_roll` across 4 real SOC phishing archetypes)**:
  1. **`pattern_roll < 0.18` (18%) — Raw IPv4 URL**:
     - Line 137: `rng.integers(11, 245, size=4)` returns a 4-element NumPy array of octets in `[11, 244]`; generator comprehension converts each to `str` and joins with `"."` (e.g., `231.91.188.90`). Produces very high `digit_count` (often 19–22).
  2. **`0.18 <= pattern_roll < 0.55` (37%) — Hyphenated Brand + Long Query + `@` Spoof**:
     - Lines 144–149: Combines hyphenated domain (`chase-verify-account-882.xyz`), query flags (`session=...&redirect=true`), and `@verify_XX` (mimicking userinfo obfuscation). High length (~80–111), high special chars (~15–19).
  3. **`0.55 <= pattern_roll < 0.82` (27%) — Multi-Subdomain Spoofing**:
     - Lines 150–155: Places `{brand}.com` at the *left* (`sbi.com.kyc-confirm-419.top`) so users scanning left-to-right think they are on `sbi.com`, when the actual apex domain is `kyc-confirm-419.top`.
  4. **`pattern_roll >= 0.82` (18%) — Short / Stealthy Phishing URL**:
     - Lines 156–158: Compact URL like `http://chase-auth.net/go?u=470` (`url_length` ~26–32, `digit_count` = 2–3, `special_char_count` = 8).
     - **Level 100 (Why this 4th archetype is crucial)**: Without it, a naive threshold like `if url_length > 60: phishing` would solve the dataset trivially. Including 18% compact phishing URLs forces models to combine lexical counts *with* `domain_age_days`!
- **Lines 161–164 (`domain_age_days`)**:
  - **14%** (`rng.random() < 0.14`): Compromised/aged domains in `[240, 2399]` days (e.g., row `1` has `1222` days, row `584` has `2269` days).
  - **86%**: Newly registered disposable domains in `[1, 219]` days.
- **Line 166**: Appends phishing dict with `"is_phishing": 1`.

---

## Block 6 (Lines 168–198): Shuffling, Vectorized Feature Extraction, & CSV Serialization

```python
168:     df = pd.DataFrame(records)
169:     df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
170: 
171:     # Compute exact URL features alongside the raw link list
172:     df["url_length"] = df["url"].str.len()
173:     df["digit_count"] = df["url"].str.count(r"\d")
174:     df["special_char_count"] = df["url"].str.count(r"[^a-zA-Z0-9]")
175: 
176:     # Reorder columns cleanly
177:     df = df[
178:         [
179:             "url",
180:             "url_length",
181:             "digit_count",
182:             "special_char_count",
183:             "domain_age_days",
184:             "is_phishing",
185:         ]
186:     ]
187:     return df
188: 
189: 
190: if __name__ == "__main__":
191:     out_dir = Path(__file__).resolve().parent / "data"
192:     out_dir.mkdir(parents=True, exist_ok=True)
193:     out_path = out_dir / "phishing_urls.csv"
194:     dataset = generate_dataset()
195:     dataset.to_csv(out_path, index=False)
196:     print(f"Saved {len(dataset)} rows to {out_path} (seed={RANDOM_SEED})")
197:     print(dataset.head(5).to_string(index=False))
198:     print("\nClass balance:\n", dataset["is_phishing"].value_counts())
```

### Line-by-Line Breakdown
- **Line 168**: Converts the 1,000-element list of dicts into a `DataFrame` with rows `0..499` all `0` and rows `500..999` all `1`.
- **Line 169**:
  - `.sample(frac=1.0, random_state=seed)`: Samples 100% of rows (`frac=1.0`) without replacement in deterministic pseudo-random order—eliminating sorted-class ordering before inspection or downstream operations.
  - `.reset_index(drop=True)`: Re-indexes rows cleanly `0..999`. **Level 0 trap**: omitting `drop=True` inserts the old shuffled index as an unwanted extra column named `'index'`.
- **Line 172 (`df["url"].str.len()`)**: Calls Pandas' vectorized `.str` string-accessor `.len()` to compute total character length for all 1,000 rows in one C-optimized pass.
- **Line 173 (`df["url"].str.count(r"\d")`)**:
  - **Level 0**: `r"\d"` is a Python **raw string literal** (`r"..."`) so the backslash passes straight to the regex engine instead of being interpreted as a Python escape sequence. `\d` matches any decimal digit (`0`–`9`), and `.str.count()` returns the total non-overlapping regex matches per string.
- **Line 174 (`df["url"].str.count(r"[^a-zA-Z0-9]")`)**:
  - **Level 0**: Inside square brackets `[...]`, a leading caret `^` means **character-class negation**. `a-zA-Z0-9` specifies all ASCII letters and digits. Therefore `[^a-zA-Z0-9]` matches **every character that is neither an ASCII letter nor a digit** (`:`, `/`, `.`, `-`, `_`, `?`, `=`, `&`, `@`, `%`, etc.).
  - **Level 100**: Notice underscore `_` is NOT in `a-zA-Z0-9`, so `_` (e.g., `cmd=_login`, `utm_campaign`) counts as a special character—matching `not ch.isalnum()` in `app.py` 100% identically across all 1,000 ASCII URLs!
- **Lines 177–187**: Selects columns in canonical schema order and returns `df`.
- **Line 190 (`if __name__ == "__main__":`)**: Standard Python entrypoint guard. Ensures generating/writing CSV happens *only* when executed directly (`python generate_dataset.py`), NOT if another script runs `import generate_dataset`.
- **Line 191 (`Path(__file__).resolve().parent / "data"`)**: `__file__` is the script path; `.resolve()` converts symlinks/`..` into an absolute canonical path; `.parent` gets the project root directory; `/` joins `"data"`.
- **Line 192 (`out_dir.mkdir(parents=True, exist_ok=True)`)**: Creates `data/` idempotently (`parents=True` creates missing intermediate dirs; `exist_ok=True` prevents `FileExistsError` on re-runs).
- **Line 193–195**: Writes `data/phishing_urls.csv` with `index=False` (critical! Otherwise Pandas writes an unnamed `0..999` column that loads back as `'Unnamed: 0'`).
- **Lines 196–198**: Prints row count, first 5 rows (`to_string(index=False)` avoids truncating columns), and class counts (`500` / `500`).

---

# Part 2: Cell-by-Cell & Line-by-Line Walkthrough of `phishing_url_detection.ipynb` (Cells 0–15)

## Cell 0 (Markdown): Case Study Framing
Introduces **Case Study 168: Voting Ensemble for Phishing URL Detection**, establishing the bank security use case, Pandas feature extraction, three single classifiers, soft `VotingClassifier`, **Test F1** benchmarking, and model export for Streamlit.

---

## Cell 1 (Code, `exec=1`): Imports, Plot Styling & Random State

```python
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

sns.set_theme(style='whitegrid')
RANDOM_STATE = 42
```

### Line-by-Line Explanation
- **`import os`**: Standard library OS helpers, used in Cell 15 for `os.makedirs('models', exist_ok=True)`.
- **`import joblib`**: High-efficiency serialization library preferred by Scikit-Learn for objects containing NumPy arrays (weights, tree thresholds, KNN point matrices).
- **`numpy`, `pandas`, `matplotlib.pyplot`, `seaborn`**: Core numerical, tabular, and statistical plotting stack.
- **`train_test_split, cross_val_score`**: Data splitting (holdout) and k-fold cross-validation utilities.
- **`make_pipeline`**: Shorthand factory wrapping sequential `Transformer -> ... -> Estimator` steps into a single `Pipeline` object (auto-naming lowercase steps like `'standardscaler'` and `'logisticregression'`).
- **`StandardScaler`**: Zero-mean, unit-variance feature standardization transformer.
- **`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`**: The three heterogeneous supervised classifiers required by Case Study 168.
- **`VotingClassifier`**: Ensemble meta-estimator aggregating heterogeneous models via `'hard'` or `'soft'` voting.
- **`sklearn.metrics` imports**: Evaluation functions (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, `confusion_matrix`, `ConfusionMatrixDisplay`).
- **`sns.set_theme(style='whitegrid')`**: Sets clean white backgrounds with subtle gridlines across all Matplotlib/Seaborn figures.
- **`RANDOM_STATE = 42`**: Global seed ensuring deterministic train/test split, deterministic Logistic Regression solver behavior, and deterministic Decision Tree tie-breaking.

---

## Cell 2 (Code, `exec=2`): Loading CSV & Inspecting Shape/Head

```python
df = pd.read_csv('data/phishing_urls.csv')
print('Dataset shape:', df.shape)
df.head(8)
```

### Line-by-Line & Output Analysis
- **`pd.read_csv('data/phishing_urls.csv')`**: Parses CSV into DataFrame `df`.
- **`df.shape`**: Prints **`Dataset shape: (1000, 6)`** (1,000 rows × 6 columns).
- **`df.head(8)`**: Displays rows `0..7` (Jupyter auto-renders the last expression as an HTML table):
  - Notice Row `0`: `http://chase-auth.net/go?u=470` (`len=30, digits=3, spec=8, age=69, is_phishing=1`) — compact stealthy phish!
  - Row `1`: `http://citi-auth.info/go?u=413` (`len=30, digits=3, spec=8, age=1222, is_phishing=1`) — compact stealthy phish on an **aged 1,222-day compromised domain**!
  - Row `2`: `http://231.91.188.90/paypal/secure/session-check...` (`len=70, digits=20, spec=14, age=219, is_phishing=1`) — raw IP phish!
  - Row `4`: `https://my.americanexpress.com/personal/checking...` (`len=61, digits=4, spec=9, age=3785, is_phishing=0`) — legitimate link containing digits!

---

## Cell 3 (Code, `exec=3`): Schema, Null Check & Class Balance

```python
print(df.info())
print('\nMissing values:\n', df.isnull().sum())
print('\nClass distribution:\n', df['is_phishing'].value_counts())
```

### Line-by-Line & Verified Output
- **`df.info()`**: Prints column names, non-null counts (`1000 non-null` for all 6 columns), dtypes (`str` for `url` in Pandas 2.x/3.x Arrow/string representation, `int64` for the 5 numeric columns), and memory footprint (`109.3 KB`). *(Note: `df.info()` writes directly to stdout and returns `None`, which is why `print(df.info())` prints `None` at the bottom.)*
- **`df.isnull().sum()`**: Boolean mask of nulls summed column-wise -> **`0` missing values across all 6 columns**.
  - **Level 100**: In real production WHOIS feeds, `domain_age_days` occasionally fails to resolve (`NaN`). We would insert `SimpleImputer(strategy='median')` inside a `ColumnTransformer` / `Pipeline` before `StandardScaler` so imputation learns medians strictly on `X_train`.
- **`df['is_phishing'].value_counts()`**: Confirms exact balance: **`1: 500`**, **`0: 500`**.

---

## Cell 4 (Markdown) & Cell 5 (Code, `exec=4`): Vectorized Pandas Feature Extraction & Grouped Summary

```python
df['url_length'] = df['url'].str.len()
df['digit_count'] = df['url'].str.count(r'\d')
df['special_char_count'] = df['url'].str.count(r'[^a-zA-Z0-9]')

feature_cols = ['url_length', 'digit_count', 'special_char_count', 'domain_age_days']
df[feature_cols + ['is_phishing']].groupby('is_phishing').describe().T
```

### Line-by-Line Explanation
- **Lines 1–3**: Explicitly demonstrates computing the three lexical features directly from raw `df['url']` strings using `.str.len()`, `.str.count(r'\d')`, and `.str.count(r'[^a-zA-Z0-9]')` (satisfying Objective 1 of Case Study 168).
- **Line 5 (`feature_cols = ...`)**: Defines the exact 4-feature schema contract (`['url_length', 'digit_count', 'special_char_count', 'domain_age_days']`).
- **Line 6**: Slices the 4 features + label, groups by `is_phishing` (`0` vs `1`), computes `.describe()` (8 summary statistics per feature), and transposes (`.T`) so features sit vertically for clean side-by-side comparison.

### Verified Grouped Statistics (Exact Output)

| Feature | Stat | Legitimate (`0`, n=500) | Phishing (`1`, n=500) | Analytical Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **`url_length`** | Mean ± Std | `50.82 ± 24.45` | `76.80 ± 22.83` | Phishing URLs average +26 chars longer, **but** legit max (`124`) exceeds phish max (`111`), and phish min is `26`! |
| | Median [IQR] | `44.0` [`38.0`–`51.0`] | `80.0` [`67.0`–`95.0`] | Clear median shift (+36 chars), with substantial tail overlap. |
| **`digit_count`** | Mean ± Std | `2.33 ± 4.09` | `11.22 ± 5.24` | 75% of legit URLs have $\le 4$ digits (`median = 0`), while 75% of phishing URLs have $\ge 9$ digits (`median = 12`). |
| | Min / Max | `0` / `13` | `2` / `22` | Overlap exists in `[2, 13]` digits (marketing links vs stealthy phish). |
| **`special_char_count`** | Mean ± Std | `9.29 ± 4.40` | `14.79 ± 3.26` | Phishing median (`16.0`) is double legitimate median (`8.0`), though marketing legit links reach `23`. |
| | Min / Max | `5` / `23` | `8` / `19` | No single special-char cutoff cleanly separates `[8, 19]`. |
| **`domain_age_days`** | Mean ± Std | `4246.91 ± 2985.12` | `278.84 ± 485.52` | Strongest single separator (legit median `4193` days ≈ 11.5 yrs vs phish median `122` days ≈ 4 months), yet ranges overlap (`46..2344`). |

---

## Cell 6 (Code, `exec=5`): 2×2 Feature Distribution Histograms + KDE

```python
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, col in zip(axes.ravel(), feature_cols):
    sns.histplot(data=df, x=col, hue='is_phishing', kde=True, bins=25, ax=ax, alpha=0.55)
    ax.set_title(f'Distribution of {col}')
plt.tight_layout()
plt.show()
```

### Line-by-Line Breakdown
- **`plt.subplots(2, 2, figsize=(11, 7))`**: Creates a `Figure` (`11 × 7` inches) and a `2×2` NumPy array of `Axes` objects (`axes.shape == (2, 2)`).
- **`axes.ravel()`**: Flattens the 2D `2×2` array into a 1D 4-element view (`[ax0, ax1, ax2, ax3]`) without copying data, allowing `zip(axes.ravel(), feature_cols)` to pair each subplot with one of the 4 features.
- **`sns.histplot(..., hue='is_phishing', kde=True, bins=25, ax=ax, alpha=0.55)`**:
  - `hue='is_phishing'`: Plots separate color-coded histograms for class `0` and `1`.
  - `bins=25`: Divides each feature's range into 25 equal-width intervals.
  - `alpha=0.55`: Semi-transparency so overlapping bars remain visible where both classes co-occur.
  - `kde=True`: Overlays a **Kernel Density Estimate** curve:
    $$\hat{f}_h(x) = \frac{1}{n h} \sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right)$$
    using a Gaussian kernel $K$ and Scott's bandwidth $h$ to visualize smooth probability density shapes independent of discrete bin boundaries.
- **`plt.tight_layout()`**: Automatically adjusts subplot padding so titles and tick labels never overlap.

---

## Cell 7 (Code, `exec=6`) & Cell 8 (Markdown): Pearson Correlation Matrix Heatmap

```python
plt.figure(figsize=(6, 4))
corr = df[feature_cols + ['is_phishing']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()
```

### Line-by-Line & Math Breakdown
- **`.corr()`**: Computes the $5 \times 5$ pairwise **Pearson linear correlation coefficient** matrix:
  $$r_{X,Y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}} \in [-1, +1]$$
- **`sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)`**:
  - `annot=True, fmt='.2f'`: Prints exact 2-decimal correlation values inside every cell.
  - `cmap='coolwarm', center=0`: Diverging color palette centered at `0` (cool blue = negative correlation, white = uncorrelated, warm red = positive correlation).
- **Exact Observed Correlations**:
  - With target `is_phishing`: `digit_count` (**`+0.69`**, exact `0.6872`), `domain_age_days` (**`-0.68`**, exact `-0.6805`), `special_char_count` (**`+0.58`**, exact `0.5790`), `url_length` (**`+0.48`**, exact `0.4818`).
  - Feature-to-feature: `url_length` vs `special_char_count` = **`+0.97`** (exact `0.9701`) — strong collinearity!
- **Cell 8 (Markdown)**: Summarizes the EDA insight and motivates the 80/20 stratified split.

---

## Cell 9 (Code, `exec=7`): Stratified 80/20 Train/Test Split

```python
X = df[feature_cols]
y = df['is_phishing']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
print('Train size:', X_train.shape, '| Test size:', X_test.shape)
```

### Line-by-Line Breakdown
- **`X = df[feature_cols]`**: Feature matrix DataFrame of shape `(1000, 4)` (note: `url` text is dropped here because models consume only numeric features).
- **`y = df['is_phishing']`**: 1D target `Series` of shape `(1000,)`.
- **`train_test_split(..., test_size=0.20, stratify=y, random_state=42)`**:
  - Reserves 20% (`200` rows) as an **untouched holdout test set** (`X_test`, `y_test`) and 80% (`800` rows) for cross-validation & training (`X_train`, `y_train`).
  - **Level 100 (`stratify=y`)**: Performs **Stratified Sampling** (Géron Ch. 2). Rather than flipping a coin per sample (which can accidentally yield e.g. 112 phishing / 88 legit in a small test set), `stratify=y` enforces the exact 50/50 population proportion in both splits:
    - `y_train`: **`400` Legitimate + `400` Phishing** (`(800, 4)`).
    - `y_test`: **`100` Legitimate + `100` Phishing** (`(200, 4)`).
- **Verified Output**: `Train size: (800, 4) | Test size: (200, 4)`.

---

## Cell 10 (Markdown) & Cell 11 (Code, `exec=8`): Pipelines, Ensemble Training, 5-Fold CV & Test F1 Evaluation

```python
lr_model = make_pipeline(StandardScaler(), LogisticRegression(random_state=RANDOM_STATE, max_iter=1000))
dt_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=RANDOM_STATE)
knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

voting_clf = VotingClassifier(
    estimators=[('lr', lr_model), ('dt', dt_model), ('knn', knn_model)],
    voting='soft'
)

models = {
    'Logistic Regression': lr_model,
    'Decision Tree': dt_model,
    'KNN (k=7)': knn_model,
    'Soft Voting Ensemble': voting_clf,
}

results = []
for name, clf in models.items():
    cv_f1 = cross_val_score(clf, X_train, y_train, cv=5, scoring='f1').mean()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    results.append({
        'Model': name,
        'CV F1 (Train)': round(cv_f1, 4),
        'Test Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Test Precision': round(precision_score(y_test, y_pred), 4),
        'Test Recall': round(recall_score(y_test, y_pred), 4),
        'Test F1': round(f1_score(y_test, y_pred), 4),
    })

results_df = pd.DataFrame(results).sort_values('Test F1', ascending=False).reset_index(drop=True)
results_df
```

### Deep Dive on Every Model & Line

#### 1. `lr_model = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))`
- **`StandardScaler()`**: Transforms every feature $x_j$ into its z-score using statistics computed **only on training data**:
  $$z_j = \frac{x_j - \mu_j}{\sigma_j}$$
  Exact fitted parameters on `X_train` (800 rows):
  - `url_length`: $\mu = 63.6062,\; \sigma = 27.0768$
  - `digit_count`: $\mu = 6.8050,\; \sigma = 6.4838$
  - `special_char_count`: $\mu = 12.0150,\; \sigma = 4.7389$
  - `domain_age_days`: $\mu = 2326.5400,\; \sigma = 2946.8962$
- **`LogisticRegression`**: Linear classifier modeling class probability via the logistic **sigmoid** function:
  $$\hat{p}(y=1 \mid z) = \sigma(w^T z + b) = \frac{1}{1 + e^{-(w^T z + b)}}$$
  Minimizing **L2-regularized binary cross-entropy (log loss)**:
  $$J(w, b) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log\hat{p}^{(i)} + (1 - y^{(i)})\log(1 - \hat{p}^{(i)})\right] + \frac{1}{2C}\|w\|_2^2$$
  where default `C = 1.0`, solver = `'lbfgs'` (quasi-Newton optimizer), and `max_iter=1000` (10× higher than default `100` to guarantee convergence without `ConvergenceWarning`).
- **Level 100 (Exact Fitted Weights)**: `w = [-3.3623, +6.0078, +0.5101, -3.3395]`, `b = -0.5091`. Why is `url_length` negative (`-3.3623`) despite $+0.4818$ raw correlation? Because of multicollinearity with `special_char_count` (`r = 0.9701`): holding digits & special chars fixed, extra *alphabetic* path characters correlate with clean corporate deep-links (max length 124 vs phishing max 111)!

#### 2. `dt_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)`
- **Algorithm (CART)**: Classification and Regression Trees greedily search all `(feature j, threshold t)` pairs to minimize the weighted **Gini impurity** of child nodes:
  $$G_i = 1 - \sum_{k \in \{0,1\}} p_{i,k}^2 = 2\,p_{i,1}(1 - p_{i,1}), \qquad J(j, t) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$
- **Why no `StandardScaler`?**: Single-feature inequalities ($x_j \le t$) are **monotonically scale-invariant**—multiplying `domain_age_days` by 1,000 changes the threshold number, never the split partition or Gini gain.
- **Regularization Hyperparameters**:
  - `max_depth=4`: Bounds tree depth to 4 levels ($\le 2^4 = 16$ leaves; actual fitted tree has depth `4` and **`10` leaves**).
  - `min_samples_leaf=5`: Every leaf must contain at least 5 training URLs. Prevents overfitting isolated outliers and prevents extreme `0.0/1.0` leaf probabilities from dominating Soft Voting! (For example, the main phishing leaf has `338` samples—`4` legit, `334` phishing—producing a well-calibrated probability of `334 / 338 = 0.9882`!)
  - **Root split**: `domain_age_days <= 219.50` reduces root Gini from `0.5000` (`800` samples, 400/400) down to `0.1953` (left, `383` samples) and `0.2429` (right, `417` samples).

#### 3. `knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))`
- **Lazy (Instance-Based) Learner**: Stores the 800 scaled training vectors in memory ($O(1)$ training math) and classifies each test URL by finding its $k=7$ closest neighbors in standardized 4D **Euclidean ($L_2$) space**:
  $$d(z, z^{(i)}) = \sqrt{\sum_{j=1}^{4} (z_j - z_j^{(i)})^2}$$
  Predicted probability = fraction of the 7 nearest neighbors belonging to class `1` (values in $\{0/7, 1/7, \dots, 7/7\}$).
- **Why `k=7` (odd) + `StandardScaler`?**
  - Without scaling, `domain_age_days` ($\sigma = 2946.9$) would dwarf `digit_count` ($\sigma = 6.5$) by $\sim 450\times$, making lexical features mathematically invisible!
  - Odd `k=7` eliminates binary tie votes (`3` vs `4`) and smooths local decision noise compared to $k=1$ (overfits) or $k=3$.

#### 4. `voting_clf = VotingClassifier(estimators=[('lr', lr_model), ('dt', dt_model), ('knn', knn_model)], voting='soft')`
- Registers the 3 estimators under string keys `'lr'`, `'dt'`, `'knn'` (accessible later via `model.named_estimators_[key]`).
- **`voting='soft'`**: Computes the unweighted arithmetic mean of predicted class probabilities (uniform default `weights=None` $\Rightarrow w = [1, 1, 1]$):
  $$P_{\text{soft}}(y=1 \mid x) = \frac{1}{3} \Big[ P_{\text{LR}}(1 \mid x) + P_{\text{DT}}(1 \mid x) + P_{\text{KNN}}(1 \mid x) \Big], \qquad \hat{y} = \mathbb{I}\!\left(P_{\text{soft}}(y=1 \mid x) \ge 0.5\right)$$

#### 5. Leakage-Free Evaluation Loop (`cross_val_score` + Holdout Metrics)
- **`cross_val_score(clf, X_train, y_train, cv=5, scoring='f1')`**:
  - Splits the 800 `X_train` rows into **5 stratified folds** (640 train / 160 val per fold) and fits/evaluates `clf` 5 separate times.
  - **Level 100 (Zero Data Leakage)**: Because `StandardScaler` sits *inside* `make_pipeline` (and inside `voting_clf`), each of the 5 CV folds computes $\mu, \sigma$ strictly on its 640 training rows—never touching the 160 validation rows, and `X_test` remains 100% unseen until `clf.predict(X_test)`!
- **Metrics Computed on `X_test` (200 rows)**:
  $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Exact Verified Output (`results_df`)**:
  - **`KNN (k=7)`**: CV F1 `0.9926` (folds `[1.0, 0.9877, 0.9938, 1.0, 0.9816]`), Test Acc `0.9900`, Prec `0.9804`, Rec `1.0000`, **Test F1 `0.9901`**
  - **`Soft Voting Ensemble`**: CV F1 `0.9863` (folds `[1.0, 0.9814, 0.9877, 0.9811, 0.9816]`), Test Acc `0.9900`, Prec `0.9804`, Rec `1.0000`, **Test F1 `0.9901`**
  - **`Decision Tree`**: CV F1 `0.9692` (folds `[0.9816, 0.963, 0.9689, 0.9571, 0.9756]`), Test Acc `0.9850`, Prec `0.9709`, Rec `1.0000`, **Test F1 `0.9852`**
  - **`Logistic Regression`**: CV F1 `0.9671` (folds `[0.9697, 0.9634, 0.9634, 0.975, 0.9639]`), Test Acc `0.9400`, Prec `0.9000`, Rec `0.9900`, **Test F1 `0.9429`**

---

## Cell 12 (Code, `exec=9`): Horizontal Test F1 Comparison Barplot

```python
plt.figure(figsize=(8, 4))
ax = sns.barplot(data=results_df, x='Test F1', y='Model', hue='Model', palette='viridis', legend=False)
ax.set_xlim(0.80, 1.0)
for container in ax.containers:
    ax.bar_label(container, fmt='%.4f', padding=4)
plt.title('Test F1 Score Comparison: Single Classifiers vs Soft Voting Ensemble')
plt.tight_layout()
plt.show()
```

### Line-by-Line Breakdown
- **`hue='Model', palette='viridis', legend=False`**: Seaborn 0.13+ best practice (passing `palette` without `hue` triggers deprecation warnings; setting `legend=False` suppresses the redundant legend since model names already sit on the y-axis).
- **`ax.set_xlim(0.80, 1.0)`**: Zooms the x-axis onto `[0.80, 1.00]` to visually separate `0.9429` vs `0.9852` vs `0.9901` (important: always note the truncated baseline clearly in viva so it isn't mistaken for `0.00`).
- **`ax.bar_label(container, fmt='%.4f', padding=4)`**: Iterates Matplotlib `BarContainer` objects to annotate exact 4-decimal Test F1 values 4 points past each bar tip.

---

## Cell 13 (Code, `exec=10`): Classification Report & Side-by-Side Confusion Matrices

```python
y_pred_ens = voting_clf.predict(X_test)
print('Soft Voting Ensemble Classification Report:\n')
print(classification_report(y_test, y_pred_ens, target_names=['Legitimate (0)', 'Phishing (1)']))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_estimator(lr_model, X_test, y_test, ax=axes[0], cmap='Blues')
axes[0].set_title('Logistic Regression')
ConfusionMatrixDisplay.from_estimator(voting_clf, X_test, y_test, ax=axes[1], cmap='Greens')
axes[1].set_title('Soft Voting Ensemble')
plt.tight_layout()
plt.show()
```

### Line-by-Line & Verified Results
- **`classification_report(...)`**:
  - `Legitimate (0)`: Precision **`1.00`**, Recall **`0.98`**, F1 **`0.99`**, Support `100`
  - `Phishing (1)`: Precision **`0.98`**, Recall **`1.00`**, F1 **`0.99`**, Support `100`
  - `accuracy`: **`0.99`** (`200` total)
- **`ConfusionMatrixDisplay.from_estimator(...)`**: Computes predictions internally on `(X_test, y_test)` and plots annotated $2\times 2$ heatmaps:
  - **Logistic Regression (`axes[0]`)**: `[[89, 11], [1, 99]]` — **11 False Positives** (legitimate banking deep-links flagged as phishing) + **1 False Negative** (row `584`, compromised aged phishing domain missed at `0.3778`).
  - **Soft Voting Ensemble (`axes[1]`)**: `[[98, 2], [0, 100]]` — **0 False Negatives** (100% phishing recall!) and only **2 False Positives** (rows `564` and `34`), slashing false alarms by **81.8%** relative to Logistic Regression!

---

## Cell 14 (Markdown) & Cell 15 (Code, `exec=11`): Joblib Persistence, Round-Trip Verification & 8-URL Sanity Loop

```python
os.makedirs('models', exist_ok=True)
model_path = 'models/phishing_voting_ensemble.joblib'
joblib.dump(voting_clf, model_path)
print(f'Saved ensemble model to {model_path}')

# Quick sanity check by reloading
loaded_model = joblib.load(model_path)

test_cases = [
    ('https://www.chase.com/personal/checking', 4500, 'Legitimate'),
    ('https://www.paypal.com/us/home', 8200, 'Legitimate'),
    ('https://online.hdfcbank.com/login', 5100, 'Legitimate'),
    ('https://www.sbi.co.in/web/personal-banking', 6200, 'Legitimate'),
    ('http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth', 12, 'Phishing'),
    ('http://192.168.44.19/paypal/webscr/cmd=_login?id=482910&token=991x', 3, 'Phishing'),
    ('https://sbi.com.kyc-confirm-419.top/portal/kyc/update-details?ref=77211&auth=1', 18, 'Phishing'),
    ('http://hdfc-unlock-card-305.info/auth/confirm-identity?session=551029&redirect=true', 27, 'Phishing'),
]

rows = []
for url, age, expected in test_cases:
    feats = pd.DataFrame([{
        'url_length': len(url),
        'digit_count': sum(c.isdigit() for c in url),
        'special_char_count': sum(not c.isalnum() for c in url),
        'domain_age_days': age,
    }])
    pred = loaded_model.predict(feats)[0]
    prob = loaded_model.predict_proba(feats)[0][1]
    rows.append({
        'URL': url,
        'Expected': expected,
        'Predicted': 'Phishing' if pred == 1 else 'Legitimate',
        'Phishing Prob': round(float(prob), 4),
    })

pd.DataFrame(rows)
```

### Line-by-Line Breakdown
- **`os.makedirs('models', exist_ok=True)`**: Ensures the `models/` output directory exists without failing if already present.
- **`joblib.dump(voting_clf, model_path)`**: Serializes the entire fitted `VotingClassifier` object graph to disk—crucially bundling both `StandardScaler` instances inside `lr` and `knn`, the fitted `LogisticRegression` weights, the fitted `DecisionTreeClassifier`, and the fitted 800-point `KNeighborsClassifier` index.
- **`loaded_model = joblib.load(model_path)`**: Immediately reloads from disk to verify **serialization round-trip integrity** before handing off to `app.py`.
- **`for url, age, expected in test_cases:`**: Unpacks each 3-tuple, builds a 1-row `DataFrame` with identical feature definitions (`len(url)`, `sum(c.isdigit() ...)`, `sum(not c.isalnum() ...)`, `age`), runs `.predict(feats)[0]` and `.predict_proba(feats)[0][1]` (class-1 phishing probability), and displays all 8 verified results (`0.0004`, `0.0000`, `0.0004`, `0.0000`, `0.9857`, `0.9961`, `0.9766`, `0.9540`) matching [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) to the fourth decimal place.
