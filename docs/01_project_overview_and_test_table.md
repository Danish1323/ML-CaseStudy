# Case Study 168: Project Overview, Architecture, Metrics & 8-URL Test Table

> **Problem Statement (Case Study no. 168 — Module VIII: Dimensionality Reduction & Ensembles | CO5)**
> A bank's security team wants to flag suspicious links in customer emails before customers click them. Combine three classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`) in a soft voting ensemble (`VotingClassifier`) using features from URL text and domain age, and deploy a Streamlit app where a user pastes a link and sees whether it looks like phishing (*with proper justification*).

---

## 1. Executive Summary & Architectural Overview

Phishing attacks targeting banking customers remain one of the highest-impact threat vectors in financial cybersecurity. Traditional static blocklists catch **known** malicious domains only *after* a threat feed ingests and publishes them—leaving a dangerous "zero-hour" exposure window whenever an attacker registers a fresh lookalike domain (`chase-verify-account-882.xyz`) and blasts thousands of customer emails within minutes.

This project solves that zero-hour detection problem by building an end-to-end **Machine Learning Phishing URL Detection Pipeline** with four tightly coupled stages:

1. **Deterministic Synthetic Data Engine** ([generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py)) — Generates a reproducible, balanced 1,000-URL dataset (`RANDOM_SEED = 42`) modeling both clean banking routes and four realistic phishing link archetypes with **intentional boundary overlap** so single-threshold heuristics fail.
2. **Feature Engineering & Model Training Notebook** ([phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb)) — Extracts three lexical features (`url_length`, `digit_count`, `special_char_count`) via vectorized Pandas string methods, pairs them with `domain_age_days`, performs EDA, trains three diverse base classifiers inside leakage-free Pipelines, combines them into a `VotingClassifier(voting='soft')`, compares all four models on **Test F1**, and serializes the winning ensemble.
3. **Serialized Inference Artifact** ([models/phishing_voting_ensemble.joblib](file:///Users/danishshaikh1423/ML%20Case%20Study/models/phishing_voting_ensemble.joblib)) — Packages the fitted `VotingClassifier` together with its embedded `StandardScaler` transformers for `LogisticRegression` and `KNeighborsClassifier`, eliminating training-serving skew.
4. **Interactive Security Analyst Web App** ([app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py)) — Serves real-time predictions over Streamlit with `st.text_input`, `st.number_input`, `st.error`/`st.success` verdicts, `st.table` extracted feature summaries, a transparent per-estimator soft-voting probability breakdown, 8 examiner-ready preset test URLs, and a production **live blocklist** defense-in-depth warning.

---

## 2. Repository File Map

| Deliverable | File Path | Role & Exact Technical Highlights |
| :--- | :--- | :--- |
| **Dataset Generator** | [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py) | 198-line Python script using `np.random.default_rng(42)` to synthesize 500 legitimate + 500 phishing URLs and compute lexical features |
| **Seeded Dataset** | [data/phishing_urls.csv](file:///Users/danishshaikh1423/ML%20Case%20Study/data/phishing_urls.csv) | 1,000 rows × 6 columns (`url`, `url_length`, `digit_count`, `special_char_count`, `domain_age_days`, `is_phishing`), zero nulls |
| **Training Notebook** | [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) | 16 cells (4 markdown, 12 executed code cells) covering EDA, 80/20 stratified split, 5-fold CV, Test F1 benchmarking, confusion matrices, and 8-URL sanity check |
| **Saved Ensemble** | [models/phishing_voting_ensemble.joblib](file:///Users/danishshaikh1423/ML%20Case%20Study/models/phishing_voting_ensemble.joblib) | Joblib-serialized `VotingClassifier(voting='soft')` containing `lr` Pipeline, `dt` tree, and `knn` Pipeline |
| **Streamlit App** | [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) | 159-line web interface with `@st.cache_resource`, sidebar presets, `st.text_input`, `st.error`/`st.success`, `st.table`, and `named_estimators_` vote breakdown |
| **Dependencies** | [requirements.txt](file:///Users/danishshaikh1423/ML%20Case%20Study/requirements.txt) | Pins minimum compatible versions (`numpy>=2.0`, `pandas>=2.2`, `scikit-learn>=1.6`, `matplotlib>=3.9`, `seaborn>=0.13`, `streamlit>=1.40`, `joblib>=1.4`) |
| **Documentation** | [docs/](file:///Users/danishshaikh1423/ML%20Case%20Study/docs) | Complete 4-part examiner defense & line-by-line code reference |

---

## 3. End-to-End System Architecture & Data Flow

### 3.1 Mermaid System Diagram (Training + Serving + Production Gateway)

```mermaid
flowchart LR
    subgraph OFFLINE ["1. Offline Training & Serialization Pipeline"]
        A["generate_dataset.py (seed=42)"] --> B["data/phishing_urls.csv (1,000 rows)"]
        B --> C["Pandas Feature Verification + EDA"]
        C --> D["Stratified 80/20 Split (800 Train / 200 Test)"]
        D --> E1["Pipeline: StandardScaler + LogisticRegression"]
        D --> E2["DecisionTreeClassifier (max_depth=4, min_samples_leaf=5)"]
        D --> E3["Pipeline: StandardScaler + KNeighborsClassifier (k=7)"]
        E1 --> F["VotingClassifier (voting='soft')"]
        E2 --> F
        E3 --> F
        F --> G["5-Fold CV + Test F1 Evaluation (0.9901)"]
        G --> H["joblib.dump -> models/phishing_voting_ensemble.joblib"]
    end

    subgraph ONLINE ["2. Online Streamlit Inference App (app.py)"]
        U["User / SOC Analyst Pastes URL + Domain Age"] --> I["extract_url_features() (Parity Contract)"]
        H -->|"Loaded once via @st.cache_resource"| M["Cached VotingClassifier"]
        I --> M
        M --> V["st.error / st.success Verdict + Phishing %"]
        M --> T1["st.table: Extracted 4 Features"]
        M -->|"model.named_estimators_"| T2["st.table: LR / DT / KNN / Soft Average"]
    end
```

### 3.2 ASCII Pipeline Trace (Data Shape & Transformations)

```text
[Raw Input]
  url = "http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth"
  domain_age_days = 12
        │
        ▼  extract_url_features()  ──► 1x4 DataFrame (FEATURE_COLS contract)
  [url_length=71, digit_count=9, special_char_count=14, domain_age_days=12]
        │
        ├──────────────────────────┬──────────────────────────┐
        ▼ (lr Pipeline)            ▼ (dt Classifier)          ▼ (knn Pipeline)
  StandardScaler (z-score)   Raw 4D threshold splits    StandardScaler (z-score)
        │                          │                          │
        ▼                          ▼                          ▼
  LogisticRegression         DecisionTree (depth=4)     KNeighbors (k=7, L2 dist)
  P(phish) = 0.9690          P(phish) = 0.9882          P(phish) = 1.0000
        │                          │                          │
        └──────────────────────────┼──────────────────────────┘
                                   ▼
                Soft Voting Average: (0.9690 + 0.9882 + 1.0000) / 3
                                   │
                                   ▼
                P_ensemble(y=1 | x) = 0.9857 (98.57% >= 50%) ->🚨 PHISHING DETECTED
```

---

## 4. Justification of Feature Engineering

Why these exact four features (`url_length`, `digit_count`, `special_char_count`, `domain_age_days`)? Each feature targets a structural economic constraint faced by phishing campaigns:

| Feature | Extraction Logic (Training / Serving) | Legit Mean ± Std (Median) | Phishing Mean ± Std (Median) | Pearson $r$ with `is_phishing` | Security Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`url_length`** | `.str.len()` / `len(url)` | `50.82 ± 24.45` (`44.0`) | `76.80 ± 22.83` (`80.0`) | **`+0.4818`** | Attackers embed spoofed brand names, action verbs, fake session tokens, and redirect parameters, inflating URL character length. |
| **`digit_count`** | `.str.count(r'\d')` / `sum(ch.isdigit())` | `2.33 ± 4.09` (`0.0`) | `11.22 ± 5.24` (`12.0`) | **`+0.6872`** | Legitimate banking portals mostly use clean alphabetic paths (`/personal/checking`); phishing links rely on raw IPv4 octets, random campaign IDs (`-882`), and session hashes (`991823`). |
| **`special_char_count`** | `.str.count(r'[^a-zA-Z0-9]')` / `sum(not ch.isalnum())` | `9.29 ± 4.40` (`8.0`) | `14.79 ± 3.26` (`16.0`) | **`+0.5790`** | Hyphenated spoof domains (`-`), multi-level dots (`.`), query delimiters (`?`, `&`, `=`), underscores (`_`), and credential-masking `@` symbols drive up non-alphanumeric counts. |
| **`domain_age_days`** | Simulated WHOIS/RDAP age (`int64`) | `4246.91 ± 2985.12` (`4193.0`) | `278.84 ± 485.52` (`122.0`) | **`-0.6805`** | Banks operate decades-old domains (`chase.com`, `sbi.co.in`); phishing domains are burned and rotated rapidly after blocklisting, clustering under 220 days. |

### Crucial Statistical Finding: Complete Correlation Matrix & Multicollinearity
From the pairwise Pearson correlation matrix computed across all 1,000 rows of [data/phishing_urls.csv](file:///Users/danishshaikh1423/ML%20Case%20Study/data/phishing_urls.csv):

| Feature | `url_length` | `digit_count` | `special_char_count` | `domain_age_days` | `is_phishing` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`url_length`** | `1.0000` | `0.7325` | **`0.9701`** | `-0.3343` | `+0.4818` |
| **`digit_count`** | `0.7325` | `1.0000` | `0.7935` | `-0.4670` | **`+0.6872`** |
| **`special_char_count`** | **`0.9701`** | `0.7935` | `1.0000` | `-0.4038` | `+0.5790` |
| **`domain_age_days`** | `-0.3343` | `-0.4670` | `-0.4038` | `1.0000` | **`-0.6805`** |
| **`is_phishing`** | `+0.4818` | **`+0.6872`** | `+0.5790` | **`-0.6805`** | `1.0000` |

Why does that **`r = 0.9701`** collinearity between `url_length` and `special_char_count` matter? When `LogisticRegression` fits all four features jointly, its weight for `url_length` turns negative (`-3.3623`) while `digit_count` (`+6.0078`) and `special_char_count` (`+0.5101`) remain positive: once digits and symbols are accounted for, additional *alphabetic* length (such as clean long banking paths `/investments/retirement` or marketing deep-links reaching up to `124` characters vs. phishing max `111`) actually reduces phishing log-odds! Both the linear model and the Decision Tree (`url_length > 111.50 -> Legitimate`) discover this subtle structural signal automatically.

---

## 5. Dataset Design: Why Controlled Overlap Matters

A common mistake in academic ML demos is generating a "toy" dataset where legitimate URLs never contain digits (`digit_count == 0`) and phishing URLs never exceed 200 days of domain age. On a trivially separable dataset, even a 1-line `if domain_age_days < 300` rule gets 100% accuracy, rendering an ensemble meaningless.

In [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py) (`n_samples=1000`, `RANDOM_SEED=42`), we deliberately engineered **controlled realistic noise and distribution overlap**:

1. **Realistic Noise Inside Legitimate URLs (500 rows, `is_phishing = 0`)**:
   - **5%** still use legacy `http://` rather than `https://`.
   - **42%** carry numeric/query components: 16% pagination (`?page=1..24`), 12% dated articles (`/article-2020..2026`), and **14% long banking marketing deep-links** (`/offers/card-benefits-XXX?utm_campaign=...&ref_id=...&lang=en_US`) reaching **124 characters, 13 digits, and 23 special characters**!
   - **~15%** simulate newer partner portals/subdomains (`domain_age_days` in `[25, 259]`, observed min = `46`), overlapping directly into the young-domain phishing regime.
2. **Four Diverse Phishing Archetypes (500 rows, `is_phishing = 1`)**:
   - **18% Raw IPv4 URLs**: `http://231.91.188.90/paypal/secure/session-check?id=...` (up to 22 digits).
   - **37% Hyphenated Brand Impersonation + Query Strings**: e.g., `http://chase-verify-account-882.xyz/login.php?session=...&user=@verify_...`.
   - **27% Multi-Subdomain Spoofing**: e.g., `https://sbi.com.kyc-confirm-419.top/portal/...` (tricks left-to-right human scanning).
   - **18% Short / Stealthy Phishing URLs**: e.g., `http://chase-auth.net/go?u=470` (only **26–30 characters**, **2–3 digits**, **8 special characters**)—specifically included so naive length/symbol thresholds fail!
   - **~14%** sit on **compromised older domains** (`domain_age_days` in `[240, 2399]`, observed max = `2344`), directly overlapping legitimate domain ages.

---

## 6. Single-Model vs. Ensemble Comparison (Verified Results)

Evaluated on the stratified 80/20 split (`800` train, `200` untouched holdout test; `RANDOM_STATE = 42`):

| Rank | Model | 5-Fold CV F1 (Train) | Test Accuracy | Test Precision | Test Recall | **Test F1** | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Soft Voting Ensemble (`LR + DT + KNN`)** | `0.9863` | `0.9900` | `0.9804` | `1.0000` | **`0.9901`** | `[[98, 2], [0, 100]]` |
| **2** | **KNN (`n_neighbors=7`, scaled)** | `0.9926` | `0.9900` | `0.9804` | `1.0000` | `0.9901` | `[[98, 2], [0, 100]]` |
| **3** | **Decision Tree (`max_depth=4`, `min_samples_leaf=5`)** | `0.9692` | `0.9850` | `0.9709` | `1.0000` | `0.9852` | `[[97, 3], [0, 100]]` |
| **4** | **Logistic Regression (`max_iter=1000`, scaled)** | `0.9671` | `0.9400` | `0.9000` | `0.9900` | `0.9429` | `[[89, 11], [1, 99]]` |
| *Ref* | *Hard Voting Ensemble (ablation benchmark)* | — | *0.9800* | *0.9615* | *1.0000* | *0.9804* | *`[[96, 4], [0, 100]]`* |

### Empirical Proof of Why Soft Voting Wins
Comparing individual errors on the 200-sample `X_test` reveals exactly how Soft Voting outperforms both single models and Hard Voting:

1. **Rescuing Logistic Regression's False Negative (Row `584`)**:
   - URL: `http://wellsfargo-billing-alert-9781.info/auth/confirm-identity?session=992079&redirect=true&user=@verify_53` (`domain_age_days = 2269`, compromised old domain).
   - `LR` predicts `0.3778` (misses it -> False Negative!), `DT` predicts `1.0000`, `KNN` predicts `0.5714`. Soft Voting averages **`0.6498`** -> caught! (100/100 Test Recall).
2. **Beating Hard Voting on Boundary Legitimate Links (Rows `683` and `972`)**:
   - **Row `683`** (`https://www.axisbank.com/accounts/overview/article-2020`, `age=212`, Legit): `LR = 0.5081`, `DT = 0.9882`, `KNN = 0.0000`. Hard voting goes 2-to-1 Phishing (wrong), whereas Soft Voting averages `(0.5081 + 0.9882 + 0.0000) / 3 = 0.4987 < 0.50` -> **correctly saved as Legitimate!**
   - **Row `972`** (`https://www.fidelity.com/?page=1`, `age=119`, Legit): `LR = 0.5265`, `DT = 0.0000`, `KNN = 0.7143`. Hard voting goes 2-vs-1 Phishing (wrong), whereas Soft Voting averages `(0.5265 + 0.0000 + 0.7143) / 3 = 0.4136 < 0.50` -> **correctly saved as Legitimate!**
   - Result: Soft Voting cuts False Positives in **half** compared to Hard Voting (`2` FPs vs. `4` FPs; `0.9901` vs. `0.9804` Test F1).

### How the Three Base Estimators Partition the Feature Space (Exact Fitted Parameters)

| Estimator | Key Hyperparameters | Fitted Decision Mechanism (`X_train`, 800 rows) | 5-Fold CV F1 Scores (Per Fold) |
| :--- | :--- | :--- | :--- |
| **`lr` (`Pipeline`)** | `StandardScaler` + `LogisticRegression(max_iter=1000, C=1.0)` | Linear logit $z = -3.3623\tilde{x}_{\text{len}} + 6.0078\tilde{x}_{\text{dig}} + 0.5101\tilde{x}_{\text{spec}} - 3.3395\tilde{x}_{\text{age}} - 0.5091$ | `[0.9697, 0.9634, 0.9634, 0.9750, 0.9639]` |
| **`dt` (`CART`)** | `max_depth=4`, `min_samples_leaf=5`, `criterion='gini'` | Depth `4`, `10` leaves; root split `domain_age_days <= 219.50`; main phishing leaf holds `338` rows (`334/338 = 0.9882`) | `[0.9816, 0.9630, 0.9689, 0.9571, 0.9756]` |
| **`knn` (`Pipeline`)** | `StandardScaler` + `KNeighborsClassifier(n_neighbors=7)` | Euclidean $L_2$ distance in 4D z-score space over 800 stored URLs ($\mu = [63.61, 6.81, 12.02, 2326.54]$) | `[1.0000, 0.9877, 0.9938, 1.0000, 0.9816]` |
| **`voting_clf`** | `VotingClassifier(voting='soft', weights=None)` | Unweighted mean $\frac{1}{3}(P_{\text{LR}} + P_{\text{DT}} + P_{\text{KNN}})$ | `[1.0000, 0.9814, 0.9877, 0.9811, 0.9816]` |

---

## 7. Production Security Architecture: Combining ML with Live Blocklists

> **Mandatory Outcome**: *"Note that URL features should be combined with live blocklists."*

Lexical features and domain age are **statistical heuristics**, not cryptographic proof of intent. Two real-world attack patterns can bypass *any* static URL-text + age model:
- **Compromised High-Reputation Domains**: An attacker compromises a 15-year-old university or small-business web server (`domain_age_days = 5,400`) and hosts a clean phishing path `/news/verify.html`.
- **Abused URL Shorteners & Redirectors**: A short link like `https://bit.ly/3xK9a` has low length (`20`), few digits (`2`), few special characters (`4`), and an old domain (`bit.ly`), yet HTTP-302 redirects the victim to a credential harvester.

In a production bank email security gateway, our Soft Voting Ensemble operates as **Tier 2** inside a **Defense-in-Depth** pipeline:

```text
Incoming Bank Email Link
   │
   ├─► [Tier 1: Deterministic Threat Intelligence & Unrolling]
   │      • Expand shorteners (bit.ly, tinyurl) via sandboxed HEAD requests
   │      • Query live blocklists: Google Safe Browsing API, PhishTank, URLhaus, Bank SOC feed
   │      • Query verified bank allowlist (exact registered eTLD+1 match)
   │      └─► Match on Blocklist? ──► HARD BLOCK immediately (< 5 ms)
   │
   ├─► [Tier 2: Zero-Day ML Ensemble Scoring (Our VotingClassifier)]
   │      • Extract lexical features + cached RDAP/WHOIS age + TLS cert age
   │      • Compute Soft Voting P(phishing)
   │
   └─► [Tier 3: Risk-Based Policy Engine]
          • P >= 0.80 ──► Quarantine email & alert SOC
          • 0.40 <= P < 0.80 ──► Deliver with "External Suspicious Link" interstitial warning banner
          • P < 0.40 ──► Allow + log telemetry for analyst feedback & drift retraining
```

---

## 8. Deliverable: Verified 8-URL Test Table (Expected vs. App Verdicts)

Every feature count and probability below was verified directly against [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) (`extract_url_features`) and [models/phishing_voting_ensemble.joblib](file:///Users/danishshaikh1423/ML%20Case%20Study/models/phishing_voting_ensemble.joblib) (`Soft Voting Ensemble`):

| # | Test URL | Age (days) | Len | Digits | Special Chars | LR / DT / KNN Phish Prob | Expected Verdict | App Verdict | Ensemble Phish Prob | Match? |
| :-: | :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :-: | :-: |
| 1 | `https://www.chase.com/personal/checking` | `4500` | `39` | `0` | `7` | `0.12%` / `0.00%` / `0.00%` | Legitimate | **Legitimate** | `0.04%` | ✅ |
| 2 | `https://www.paypal.com/us/home` | `8200` | `30` | `0` | `7` | `0.01%` / `0.00%` / `0.00%` | Legitimate | **Legitimate** | `0.00%` | ✅ |
| 3 | `https://online.hdfcbank.com/login` | `5100` | `33` | `0` | `6` | `0.11%` / `0.00%` / `0.00%` | Legitimate | **Legitimate** | `0.04%` | ✅ |
| 4 | `https://www.sbi.co.in/web/personal-banking` | `6200` | `42` | `0` | `9` | `0.01%` / `0.00%` / `0.00%` | Legitimate | **Legitimate** | `0.00%` | ✅ |
| 5 | `http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth` | `12` | `71` | `9` | `14` | `96.90%` / `98.82%` / `100.00%` | Phishing | **Phishing** | `98.57%` | ✅ |
| 6 | `http://192.168.44.19/paypal/webscr/cmd=_login?id=482910&token=991x` | `3` | `66` | `19` | `15` | `100.00%` / `98.82%` / `100.00%` | Phishing | **Phishing** | `99.61%` | ✅ |
| 7 | `https://sbi.com.kyc-confirm-419.top/portal/kyc/update-details?ref=77211&auth=1` | `18` | `78` | `9` | `16` | `94.17%` / `98.82%` / `100.00%` | Phishing | **Phishing** | `97.66%` | ✅ |
| 8 | `http://hdfc-unlock-card-305.info/auth/confirm-identity?session=551029&redirect=true` | `27` | `83` | `9` | `14` | `87.39%` / `98.82%` / `100.00%` | Phishing | **Phishing** | `95.40%` | ✅ |

### Character-Level Verification Notes (For Examiner Audit)
If an examiner hand-counts characters during the live demo, note these exact counts verified identically by both `df['url'].str.count(...)` and `app.py`'s `extract_url_features()`:
- **Test 1 (`https://www.chase.com/personal/checking`)**: `39` chars = `32` letters + `7` special characters (`:`, `/`, `/`, `.`, `.`, `/`, `/`), `0` digits.
- **Test 5 (`http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth`)**: `71` chars = `48` letters + `9` digits (`882`, `991823`) + `14` special chars (`:`, `/`, `/`, `-`, `-`, `-`, `.`, `/`, `.`, `?`, `=`, `&`, `=`, `@`).
- **Test 6 (`http://192.168.44.19/paypal/webscr/cmd=_login?id=482910&token=991x`)**: `66` chars = `32` letters + `19` digits (`1921684419` [10] + `482910` [6] + `991` [3]) + `15` special chars (`:`, `/`, `/`, `.`, `.`, `.`, `/`, `/`, `/`, `=`, `_`, `?`, `=`, `&`, `=`) — note that underscore `_` in `cmd=_login` is non-alphanumeric (`not ch.isalnum()` / `[^a-zA-Z0-9]`).
- **Test 8 (`http://hdfc-unlock-card-305.info/auth/confirm-identity?session=551029&redirect=true`)**: `83` chars = `60` letters + `9` digits (`305`, `551029`) + `14` special chars (`:`, `/`, `/`, `-`, `-`, `-`, `.`, `/`, `/`, `-`, `?`, `=`, `&`, `=`).

---

## 9. How to Reproduce & Run Locally

```bash
# 1. Activate the project virtual environment
source .venv/bin/activate

# 2. (Optional) Install dependencies if setting up a fresh environment
pip install -r requirements.txt

# 3. Regenerate the seeded 1,000-row dataset (data/phishing_urls.csv)
python generate_dataset.py

# 4. Re-execute the notebook and regenerate models/phishing_voting_ensemble.joblib
jupyter nbconvert --to notebook --execute --inplace phishing_url_detection.ipynb

# 5. Launch the interactive Streamlit Link Checker
streamlit run app.py
```

---

## 10. Recommended Study Sequence for Viva Preparation

1. Read this overview to anchor the problem statement, architecture, metrics, and 8-URL results.
2. Study [02_line_by_line_dataset_and_notebook_walkthrough.md](file:///Users/danishshaikh1423/ML%20Case%20Study/docs/02_line_by_line_dataset_and_notebook_walkthrough.md) for every line of `generate_dataset.py` and `phishing_url_detection.ipynb`.
3. Study [03_line_by_line_streamlit_app_walkthrough.md](file:///Users/danishshaikh1423/ML%20Case%20Study/docs/03_line_by_line_streamlit_app_walkthrough.md) for Streamlit's rerun architecture and every line of `app.py`.
4. Practice the 28 Viva Q&As and verbatim scripts in [04_external_examiner_viva_defense.md](file:///Users/danishshaikh1423/ML%20Case%20Study/docs/04_external_examiner_viva_defense.md).
