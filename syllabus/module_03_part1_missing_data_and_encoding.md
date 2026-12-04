# Module III (Part 1): Handling Missing Data & Encoding Categorical Variables

> **Syllabus Alignment**: *Module III — Data Preprocessing & Feature Engineering: Handling missing data, encoding categorical variables.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 2: End-to-End Machine Learning Project** (*Clean the Data*, *Scikit-Learn Design*, *Handling Text and Categorical Attributes*, pp. 70–77; plus Embeddings preview in Ch. 14).  
> **Case Study Connection**: [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py) & [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) — Case Study 168 (*Bank Email Phishing URL Detection*).

---

## 1. Why Data Preprocessing Decides 80% of Model Success

Beginners imagine Machine Learning engineers spend 90% of their day tuning exotic neural architectures. In reality, **80% of industrial ML effort goes into data cleaning, missing-value forensics, schema enforcement, and categorical encoding**—and for good reason:

1. **Algorithms speak Linear Algebra, not Strings or `NaN`s**: A `LogisticRegression`, `Ridge`, or `KNeighborsClassifier` model computes dot products $\boldsymbol{\theta}^T \mathbf{x}$ or Euclidean distances $\|\mathbf{x}^{(a)} - \mathbf{x}^{(b)}\|_2$. If a column contains `"http://"` or `".xyz"` or `NaN` (IEEE-754 floating-point *Not a Number*), matrix multiplication immediately collapses to `NaN` or raises `ValueError: could not convert string to float`.
2. **Missingness itself is often an adversarial signal**: In cybersecurity and FinTech (like Case Study 168), attackers intentionally hide WHOIS registration records (`domain_age_days = NaN`) or omit fields. Blindly deleting rows or filling a naive global mean can **erase your strongest fraud indicator**!
3. **Training-Serving Skew kills production systems**: Even if your Jupyter notebook runs cleanly on a static CSV, a live web app like [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) will crash the moment a user pastes a URL with an unseen Top-Level Domain (e.g., `.museum`) or a missing WHOIS lookup—unless your preprocessing pipeline remembers training schemas and handles unknowns gracefully.

### Scikit-Learn's Uniform Transformer Contract (Géron Ch. 2, pp. 72–73)
Every preprocessor in Scikit-Learn follows the **Estimator–Transformer** design pattern:

| Interface / Attribute | Role | Example (`SimpleImputer` / `OneHotEncoder`) |
| :--- | :--- | :--- |
| **`__init__(...)`** | Stores **hyperparameters** only (no data inspected yet) | `SimpleImputer(strategy="median")` |
| **`fit(X, y=None)`** | **Learns statistics** strictly from `X_train` (and stores them with trailing underscores `_`) | Computes per-column medians -> `imputer.statistics_` |
| **`transform(X)`** | **Applies** learned parameters to `X_train`, `X_val`, `X_test`, or live production inputs | Replaces `NaN` with `imputer.statistics_` |
| **`fit_transform(X, y=None)`** | Fits and transforms `X_train` in one optimized pass (**NEVER call on `X_test`!**) | Used only on training data |
| **`feature_names_in_`** | Stores input DataFrame column names (prevents silent column reordering) | `array(['url_length', 'domain_age_days'])` |
| **`get_feature_names_out()`** | Returns human-readable output column names after expansion (e.g., one-hot) | `array(['tld_.com', 'tld_.org', 'tld_.xyz'])` |

> **2025 Scikit-Learn Pro Tip (`transform_output="pandas"`)**:  
> By default, Scikit-Learn transformers return NumPy arrays (stripping column names and Pandas indices). Running `import sklearn; sklearn.set_config(transform_output="pandas")` makes transformers output Pandas DataFrames automatically (`Pandas in -> Pandas out`)!

---

## 2. Deep Dive: Missing Data Mechanisms (MCAR, MAR, MNAR)

Before choosing *how* to fill a blank cell, a rigorous ML engineer asks **why** the cell is blank. Statistician Donald Rubin (1976) formalized three distinct missingness mechanisms. Let $\mathbf{X} = (\mathbf{X}_{\text{obs}}, \mathbf{X}_{\text{mis}})$ denote the complete data split into observed and unobserved entries, and let $\mathbf{R}$ be a binary missingness mask ($R_{ij} = 1$ if missing, $0$ if observed).

```text
  Mechanism    What Causes Missingness?                Mathematical Condition
  ──────────────────────────────────────────────────────────────────────────────────────────
  1. MCAR      Pure random accident                    P(R | X_obs, X_mis) = P(R)
  2. MAR       Depends ONLY on OTHER observed cols     P(R | X_obs, X_mis) = P(R | X_obs)
  3. MNAR      Depends on the MISSING VALUE ITSELF     P(R | X_obs, X_mis) ≠ P(R | X_obs)
```

### 1. MCAR — Missing Completely at Random
- **Formal Definition**: The probability that an entry is missing is **completely independent** of both observed features and the unobserved value itself.
- **Concrete Examples**:
  - *Lab/Telemetry*: A WHOIS API server experiences a random 2% network timeout spike between 02:00 and 02:05 UTC, dropping `domain_age_days` uniformly across legitimate and phishing URLs alike.
  - *General*: Someone spills coffee on 5% of printed survey forms; rows are randomly lost.
- **Statistical Consequence**: Remaining complete rows form an **unbiased random subsample** of the population. Dropping rows (`dropna`) reduces sample size (higher variance), while simple mean/median imputation preserves unbiased centers (though slightly underestimates variance).

### 2. MAR — Missing at Random
- **Formal Definition**: Despite the confusing name, "Missing at Random" does **NOT** mean "completely random"! It means that **conditional on other observed features $\mathbf{X}_{\text{obs}}$**, missingness is random—i.e., *you can predict which rows are missing using other columns in your table!*
- **Concrete Examples**:
  - *Case Study 168 / Phishing*: Country-code TLDs like `.tk` (Tokelau) or `.info` use WHOIS registrars that redact creation dates 45% of the time, whereas `.com` registrars redact only 4% of the time. Once you condition on the observed `tld` column, missingness of `domain_age_days` is random!
  - *California Housing (Géron Ch. 2)*: Older rural census blocks omit `total_bedrooms` surveys more frequently than newly surveyed urban blocks—predictable from observed `longitude`, `latitude`, and `housing_median_age`.
  - *Healthcare*: Younger patients (observed `age < 25`) skip the `annual_income` field far more often than older patients.
- **Statistical Consequence**: Dropping rows **introduces bias** (you selectively delete `.tk` domains or young patients!). **Multivariate imputation (`KNNImputer` or `IterativeImputer`) shines under MAR** because it exploits correlations with the observed features (`tld`, `url_length`, `age`) to reconstruct realistic values!

### 3. MNAR — Missing Not at Random (Non-Ignorable Missingness!)
- **Formal Definition**: The probability of missingness depends **directly on the unobserved missing value itself** (even after conditioning on all observed columns!).
- **Concrete Examples**:
  - *Case Study 168 (Adversarial Phishing)*: Brand-new phishing domains registered 2 hours ago (`domain_age_days = 0.1`) deliberately pay for WHOIS privacy shields or sit on bulletproof registrars that block WHOIS queries, returning `domain_age_days = NaN`. Established banks (`chase.com`, `domain_age_days = 9,000+`) almost always publish transparent public WHOIS records. Here, **`domain_age_days` is missing *precisely because* the domain is brand-new and malicious!**
  - *Finance / Tax*: Ultra-wealthy individuals refuse to disclose `net_worth`; sensors saturate and output `NaN` whenever temperature exceeds $100^\circ\text{C}$.
- **CRITICAL TRAP**: If you naively replace missing `domain_age_days` with the dataset median (`247` days in Case Study 168, or `4,193` days among established banks!), you **disguise a 0-day phishing attack as a safe, multi-year bank domain!**
- **The Solution (`add_indicator=True`)**: Always preserve the missingness signal itself by adding a binary flag column (`domain_age_days_is_missing` $\in \{0, 1\}$) alongside the imputed numeric value!

```python
from sklearn.impute import SimpleImputer

# Appends a binary missingness indicator column (0 or 1) automatically!
imputer = SimpleImputer(strategy="median", add_indicator=True)
X_train_imp = imputer.fit_transform(X_train)
```
Now `LogisticRegression`, `DecisionTreeClassifier`, or `KNeighborsClassifier` receives **both** the filled numeric value *and* a binary `1` telling it *"WHOIS age was hidden!"*

---

## 3. Deletion vs. Imputation Strategies (With Worked Hand Calculations)

Suppose our training batch has 4 URLs with 3 features (`url_length`, `digit_count`, `domain_age_days`), and Row 3 is missing `domain_age_days`:

| Row | `url_length` | `digit_count` | `domain_age_days` | True Class |
| :-: | :-: | :-: | :-: | :--- |
| **0** | `40` | `2` | `4200` | Legit (`0`) |
| **1** | `42` | `3` | `4600` | Legit (`0`) |
| **2** | `78` | `12` | `15` | Phishing (`1`) |
| **3** | `41` | `2` | **`NaN`** | *(Wait—looks like Rows 0 & 1!)* |

### Option 1 & Option 2: Deletion (`dropna` / `drop`)
In Pandas (Géron Ch. 2, p. 70):
```python
df.dropna(subset=["domain_age_days"])   # Option 1: Drop rows with NaN
df.drop("domain_age_days", axis=1)      # Option 2: Drop entire column
```
- **When dropping rows is safe**: Missing rate is tiny ($< 1\text{–}2\%$), missingness is strictly **MCAR**, *and* your production API guarantees no `NaN`s will ever arrive at inference time (rare!).
- **When dropping columns is safe**: $> 70\text{–}80\%$ of values are missing and domain knowledge confirms low predictive signal. Dropping `domain_age_days` in Case Study 168 would destroy our strongest signal (Legit median = `4,193` days vs Phishing median = `122` days!).

### Option 3A: Univariate Imputation — `SimpleImputer`
`SimpleImputer` looks at **one column at a time** (ignoring all other columns) and fills `NaN` with a single summary statistic:
- `strategy="median"`: Best default for **skewed numeric features** (`domain_age_days`, income, housing prices) because the median is immune to extreme outliers.
  - On `[4200, 4600, 15]`, sorted values are `[15, 4200, 4600]`, so **median = `4200`**.
- `strategy="mean"`: Appropriate only for roughly symmetric, outlier-free bell-curve features.
  - On `[4200, 4600, 15]`, mean = `(4200 + 4600 + 15) / 3 = 2938.33` (dragged down sharply by the single `15`!).
- `strategy="most_frequent"` or `strategy="constant", fill_value="MISSING"`: Required for **categorical / string columns** (`tld`, `ocean_proximity`) since you cannot compute a mean or median of strings! (Note: treating `"MISSING"` as its own category via `fill_value="MISSING"` acts like a built-in missingness indicator for categoricals!)

### Option 3B: Multivariate Imputation — `KNNImputer` (Hand Calculation!)
Look closely at Row 3: `url_length = 41`, `digit_count = 2`. Intuitively, Row 3 looks almost identical to Rows 0 and 1 (short legitimate URLs), and completely unlike Row 2 (`78` chars, `12` digits)! A univariate imputer ignores `url_length` and `digit_count`, whereas **`KNNImputer`** computes similarity across *all available features*.

**How Scikit-Learn's `KNNImputer` computes distance with `NaN`s (`nan_euclidean_distances`)**:
$$d(\mathbf{x}^{(a)}, \mathbf{x}^{(b)}) = \sqrt{\frac{n_{\text{total}}}{n_{\text{shared}}} \sum_{j \in \text{shared}} \big(x_j^{(a)} - x_j^{(b)}\big)^2}$$
where $n_{\text{total}} = 3$ features and $n_{\text{shared}} = 2$ non-missing shared features (`url_length`, `digit_count`):

1. **Distance(Row 3, Row 0)**:
   $$d(3, 0) = \sqrt{\frac{3}{2} \big[(41 - 40)^2 + (2 - 2)^2\big]} = \sqrt{1.5 \times 1} = \sqrt{1.5} \approx \mathbf{1.225}$$
2. **Distance(Row 3, Row 1)**:
   $$d(3, 1) = \sqrt{\frac{3}{2} \big[(41 - 42)^2 + (2 - 3)^2\big]} = \sqrt{1.5 \times (1 + 1)} = \sqrt{3.0} \approx \mathbf{1.732}$$
3. **Distance(Row 3, Row 2)**:
   $$d(3, 2) = \sqrt{\frac{3}{2} \big[(41 - 78)^2 + (2 - 12)^2\big]} = \sqrt{1.5 \times (1369 + 100)} = \sqrt{2203.5} \approx \mathbf{46.941}$$

With `n_neighbors=2` (and `weights="uniform"`), the 2 nearest neighbors to Row 3 are **Row 0 (`4200`)** and **Row 1 (`4600`)**:
$$\hat{x}_{\text{Row 3, age}} = \frac{4200 + 4600}{2} = \mathbf{4400.0}$$
*(Notice: Always scale features BEFORE `KNNImputer` in real pipelines, otherwise `domain_age_days` swamps Euclidean distance!)*

### Option 3C: Multivariate Imputation — `IterativeImputer` (MICE Algorithm)
`IterativeImputer` implements **MICE (Multivariate Imputation by Chained Equations)**—highlighted in Géron Ch. 2 (p. 71):
1. **Step 0 (Initial Seed)**: Temporarily fill all `NaN`s in every column using a simple placeholder (e.g., column mean/median).
2. **Step 1 (Round-Robin Regression)**: Pick column $j$ (say `domain_age_days`). Temporarily mask out its originally missing entries, treat all *other* columns (`url_length`, `digit_count`, `special_char_count`) as inputs $X$, and fit a regression model (default: `BayesianRidge`, or swap in `RandomForestRegressor`) on the observed rows of column $j$ to predict better replacements for its missing rows!
3. **Step 2 (Cycle All Columns)**: Move to the next column that had missing values, using the *newly updated* `domain_age_days` column as an input!
4. **Step 3 (Iterate Until Convergence)**: Repeat Steps 1–2 for `max_iter=10` rounds (stopping early if $|\hat{X}^{(t)} - \hat{X}^{(t-1)}|$ drops below `tol=1e-3`).

```python
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (required to unlock!)
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor

knn_imp = KNNImputer(n_neighbors=5, weights="distance")
mice_imp = IterativeImputer(estimator=RandomForestRegressor(n_estimators=20, random_state=42),
                            max_iter=10, random_state=42)
```

### Imputation Arsenal Comparison Table

| Method | Mechanism | Supports Categoricals? | Time Complexity (Fit/Transform) | Pros & Best Use Cases | Traps / Limitations |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`SimpleImputer`** | Univariate summary (`mean`, `median`, `mode`, `constant`) | Yes (`most_frequent`, `constant`) | $O(m \cdot n)$ — blazing fast | Simple, zero hyperparameters, safe baseline, supports `add_indicator=True` | Ignores correlations between columns; distorts feature variance/covariance |
| **`KNNImputer`** | Weighted average of $k$ nearest complete neighbors | Numeric only (encode cats first!) | $O(m^2 \cdot n)$ — quadratic in rows! | Captures non-linear local similarity; handles MAR well | Extremely slow on $m > 50\text{k}$ rows; breaks if features aren't scaled first! |
| **`IterativeImputer` (MICE)** | Round-robin chained regressions predicting each column from others | Numeric only (unless encoded) | $O(\text{iters} \cdot n \cdot C_{\text{reg}})$ | Gold-standard statistical accuracy under MAR; customizable regressor | Still marked experimental in `sklearn`; assumes relationships are modelable; slower |

> **CRITICAL VIVA TRAP — The Global Imputation Data Leakage Bug**:  
> *"What goes wrong if you run `df['domain_age_days'].fillna(df['domain_age_days'].median())` BEFORE calling `train_test_split`?"*  
> The median is computed using **test rows** (`X_test`)! Information about the test set's distribution leaks into the training transformation, artificially inflating CV/test scores while failing to measure true generalization. Even worse, running `imputer.fit_transform(X_train)` outside cross-validation leaks validation folds into training folds! **Always put `SimpleImputer` inside a `Pipeline` and fit exclusively inside each training fold.**

---

## 4. Encoding Categorical Variables: From Strings to Safe Numbers

Categorical features come in four distinct flavors—using the wrong encoder silently corrupts mathematical geometry:

1. **Binary**: 2 mutually exclusive states (`scheme` $\in \{\text{http}, \text{https}\}$, `has_ip` $\in \{0, 1\}$).
2. **Ordinal**: Inherent rank order (`risk_tier` $\in [\text{low}, \text{medium}, \text{high}]$, `education` $\in [\text{BSc}, \text{MSc}, \text{PhD}]$).
3. **Nominal (Low Cardinality)**: No intrinsic order, few unique values (`tld` $\in \{.com, .org, .xyz, .top, .info\}$, `ocean_proximity` in Géron Ch. 2).
4. **High-Cardinality Nominal**: Hundreds to millions of unique IDs (`registrar_name`, `domain_name`, `zip_code`, `user_id`).

### Method 1: `OrdinalEncoder` (Ordered Integer Mapping)
Maps $K$ categories to integers $\{0, 1, 2, \dots, K-1\}$:

```python
from sklearn.preprocessing import OrdinalEncoder

# ALWAYS pass explicit category order for ordinal data! (Default is alphabetical!)
ord_enc = OrdinalEncoder(
    categories=[["low", "medium", "high"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)
```

- **Subtle Trap #1 (Alphabetical Default)**: Without `categories=[["low", "medium", "high"]]`, `OrdinalEncoder` sorts alphabetically: `"high" -> 0, "low" -> 1, "medium" -> 2`, completely scrambling the true rank order!
- **Subtle Trap #2 (Using `OrdinalEncoder` on Nominal Features!)**: Suppose you encode TLD nominally as `".com" -> 0, ".org" -> 1, ".xyz" -> 2`:
  - A linear model computes $\hat{y} = \theta_0 + \theta_1 \cdot \text{tld\_code}$. This forces the geometric constraint that the jump from `.com` (`0`) to `.xyz` (`2`) is **exactly twice** the jump from `.com` (`0`) to `.org` (`1`), AND that `.org` is mathematically the average of `.com` and `.xyz` ($\frac{0 + 2}{2} = 1$)!
  - A KNN classifier computes $|0 - 1| = 1 < |0 - 2| = 2$, falsely believing `.com` is twice as similar to `.org` as to `.xyz`!
  - *(Exception)*: Tree-based models (`DecisionTreeClassifier`, `RandomForest`, `XGBoost`) can split around arbitrary integers (`tld <= 1.5` and `tld <= 0.5`), though one-hot encoding or native categorical splits are still cleaner for nominal data.

### Method 2: `OneHotEncoder` (Binary Indicator Columns — Géron Ch. 2, pp. 74–76)
Creates $K$ binary columns (`0.0` or `1.0`), where exactly one bit is `"hot"` (`1`) and the rest are `"cold"` (`0`):

| URL TLD | `tld_.com` | `tld_.org` | `tld_.xyz` |
| :--- | :---: | :---: | :---: |
| `.com` | `1` | `0` | `0` |
| `.org` | `0` | `1` | `0` |
| `.xyz` | `0` | `0` | `1` |

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(
    handle_unknown="ignore",   # Unseen TLD like ".club" becomes [0, 0, 0] instead of crashing!
    sparse_output=False,       # Returns dense NumPy array (default True returns SciPy CSR matrix)
    min_frequency=10,          # Optional (sklearn 1.1+): groups rare TLDs (<10 rows) into "infrequent"!
)
```

#### Crucial Production Options in `OneHotEncoder`:
1. **`sparse_output=True` (Default) vs `False`**:
   - Suppose $m = 100{,}000$ rows and $K = 1{,}000$ categories. A dense `float64` matrix requires $100{,}000 \times 1{,}000 \times 8\text{ bytes} = \mathbf{800\text{ MB}}$ of RAM—99.9% zeros!
   - A **SciPy CSR (`Compressed Sparse Row`)** matrix stores only the $100{,}000$ nonzero coordinates (`~2.4 MB` total—a **330× memory saving**!). Use `.toarray()` or `sparse_output=False` only when $K$ is small or a downstream step requires dense arrays.
2. **`handle_unknown="ignore"` vs `"error"` vs `"infrequent_if_exist"`**:
   - With default `"error"`, if [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) receives a URL ending in `.museum` that never appeared in `X_train`, inference crashes with `ValueError: Found unknown categories ['.museum']`.
   - `"ignore"` outputs an all-zero vector `[0, 0, 0]` cleanly.
   - `"infrequent_if_exist"` (paired with `min_frequency` or `max_categories`) merges unseen categories into the `"infrequent"` bucket!

### `OneHotEncoder` vs. `pd.get_dummies()` (Classic Géron Trap — pp. 75–76)
Why do tutorials often show `pd.get_dummies(df)` while production engineers insist on `OneHotEncoder`?

| Scenario | `pd.get_dummies(df_new)` | `OneHotEncoder(handle_unknown="ignore").transform(df_new)` |
| :--- | :--- | :--- |
| **Inference batch has only `[".com", ".org"]` (no `.xyz`)** | Outputs **2 columns** -> Model expecting 3 features **CRASHES!** | Remembers `categories_` -> Outputs **3 columns** (`tld_.xyz = 0`) |
| **Inference batch contains unseen `".club"`** | Creates brand-new `tld_.club` column -> **Schema mismatch CRASH!** | Drops `".club"` cleanly -> Outputs `[0, 0, 0]` |
| **Inside `Pipeline` / `cross_val_score`** | Cannot be saved inside a `.joblib` pipeline | Serialized automatically inside `ColumnTransformer` |

---

## 5. The Dummy Variable Trap — Exact Linear Algebra & Matrix Singularity Proof!

Suppose we build an **unregularized OLS Linear Regression** model with an intercept $\theta_0$ (column $x_0 = 1$) AND all 3 one-hot columns for `tld` $\in \{.com, .org, .xyz\}$ on 4 sample URLs:

$$\hat{y} = \theta_0 (1) + \theta_1 (\text{tld}_{.\text{com}}) + \theta_2 (\text{tld}_{.\text{org}}) + \theta_3 (\text{tld}_{.\text{xyz}})$$

Look at the exact design matrix $\mathbf{X} \in \mathbb{R}^{4 \times 4}$:

$$\mathbf{X} = \begin{bmatrix}
1 & 1 & 0 & 0 \\
1 & 0 & 1 & 0 \\
1 & 0 & 0 & 1 \\
1 & 1 & 0 & 0
\end{bmatrix}
\quad
\begin{array}{l}
\leftarrow \text{Row 0: } .\text{com} \\
\leftarrow \text{Row 1: } .\text{org} \\
\leftarrow \text{Row 2: } .\text{xyz} \\
\leftarrow \text{Row 3: } .\text{com}
\end{array}$$

### Step 1: Spot the Exact Linear Dependence
Add Columns 1, 2, and 3 together row-by-row:
$$\mathbf{c}_1 + \mathbf{c}_2 + \mathbf{c}_3 =
\begin{bmatrix} 1 \\ 0 \\ 0 \\ 1 \end{bmatrix} +
\begin{bmatrix} 0 \\ 1 \\ 0 \\ 0 \end{bmatrix} +
\begin{bmatrix} 0 \\ 0 \\ 1 \\ 0 \end{bmatrix} =
\begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix} = \mathbf{c}_0 \quad \Longrightarrow \quad \mathbf{c}_0 - \mathbf{c}_1 - \mathbf{c}_2 - \mathbf{c}_3 = \mathbf{0}$$

Because one column is an exact linear combination of the others, $\mathbf{X}$ does **NOT** have full column rank: $\text{rank}(\mathbf{X}) = 3 < 4$!

### Step 2: Compute $\mathbf{X}^T \mathbf{X}$ Explicitly and Prove Singularity!
In the Normal Equation $\hat{\boldsymbol{\theta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$, let's multiply $\mathbf{X}^T \mathbf{X}$ by hand:

$$\mathbf{X}^T \mathbf{X} =
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & 0 & 0 & 1 \\
0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0
\end{bmatrix}
\begin{bmatrix}
1 & 1 & 0 & 0 \\
1 & 0 & 1 & 0 \\
1 & 0 & 0 & 1 \\
1 & 1 & 0 & 0
\end{bmatrix}
=
\begin{bmatrix}
4 & 2 & 1 & 1 \\
2 & 2 & 0 & 0 \\
1 & 0 & 1 & 0 \\
1 & 0 & 0 & 1
\end{bmatrix}$$

Look at Row 0 of $\mathbf{X}^T \mathbf{X}$ vs the sum of Rows 1, 2, and 3:
$$\text{Row}_1 + \text{Row}_2 + \text{Row}_3 = [2+1+1,\; 2+0+0,\; 0+1+0,\; 0+0+1] = [4,\; 2,\; 1,\; 1] = \text{Row}_0!$$

Subtracting Rows 1–3 from Row 0 produces an all-zero row, which immediately proves:
$$\det(\mathbf{X}^T \mathbf{X}) = \mathbf{0} \quad \Longrightarrow \quad (\mathbf{X}^T \mathbf{X})^{-1} \text{ DOES NOT EXIST!}$$

### Step 3: Why Coefficients Become Non-Unique (Infinite Solutions)
Even if you find one set of weights $(\theta_0, \theta_1, \theta_2, \theta_3)$, shifting them by *any* constant $c \in \mathbb{R}$ as $(\theta_0 + c,\; \theta_1 - c,\; \theta_2 - c,\; \theta_3 - c)$ gives the **exact same prediction on every row**:
$$(\theta_0 + c) + (\theta_1 - c)\text{tld}_{.\text{com}} + (\theta_2 - c)\text{tld}_{.\text{org}} + (\theta_3 - c)\text{tld}_{.\text{xyz}} = \theta_0 + \theta_1\text{tld}_{.\text{com}} + \theta_2\text{tld}_{.\text{org}} + \theta_3\text{tld}_{.\text{xyz}} + c(1 - 1)$$
So unregularized OLS weights become unidentifiable, explode wildly under floating-point rounding, and have meaningless standard errors/p-values!

### Four Ways to Resolve the Dummy Variable Trap
1. **Drop one category (`OneHotEncoder(drop="first")` or `drop="if_binary"`)**: Drops `tld_.com` so only $K - 1$ columns remain; `.com` becomes the **reference baseline** absorbed into intercept $\theta_0$.
   - *Subtle Scikit-Learn Gotcha*: Wait—what happens if you combine `drop="first"` AND `handle_unknown="ignore"`?! Both the dropped baseline category (`.com`) AND an unseen category (`.club`) map to `[0, 0]`, making unseen TLDs indistinguishable from `.com`! (Older `sklearn` versions disallowed this combination; modern `sklearn` warns/allows it with that ambiguity.)
2. **Use $L_2$ Regularization (`Ridge`, `LogisticRegression`)**: Adds $+\alpha \mathbf{A}$ to $\mathbf{X}^T\mathbf{X}$ (where $\mathbf{A}$ leaves intercept $\theta_0$ unpenalized), breaking symmetry uniquely so weights $\theta_1 + \theta_2 + \theta_3 = 0$ minimize $\|\mathbf{w}\|_2^2$! Keep `drop=None` with `handle_unknown="ignore"`.
3. **SVD Pseudoinverse (`LinearRegression`)**: Uses `scipy.linalg.lstsq`, returning the minimum-norm solution without inverting $\mathbf{X}^T\mathbf{X}$ (still problematic if you want statistical p-values or drop columns for linear interpretability).
4. **Tree-Based Models (`DecisionTree`, `RandomForest`, `XGBoost`)**: Do not invert $\mathbf{X}^T\mathbf{X}$; keeping all $K$ dummy columns (`drop=None`) actually helps trees isolate the baseline category in a single split (`tld_.com == 1`)!

---

## 6. High-Cardinality Categorical Encoding (Beyond Basic Syllabus!)

What if a dataset has **`registrar_name` with $K = 15{,}000$ unique registrars** or `zip_code` with $40{,}000$ codes? `OneHotEncoder` spawns $15{,}000$ columns—causing the **Curse of Dimensionality**: massive overfitting, extreme tree depth/fragmentation (trees rarely split on a column that is `1` in only 0.01% of rows), and slow training. Here are the 4 industrial solutions:

### 1. Frequency / Count Encoding
Replace each category $c$ with its training-set count $n_c$ (or proportion $n_c / m$).
- *Example*: `"GoDaddy"` appears $4{,}200$ times $\to 4200$; obscure registrar `"ShadyHost-BZ"` appears $3$ times $\to 3$.
- *Pros*: 1 single numeric column, captures popularity/rarity instantly.
- *Cons*: Collisions if two completely different categories happen to have the exact same frequency; no target relationship encoded.

### 2. Target Encoding (`TargetEncoder` in Scikit-Learn 1.3+) — With Empirical Bayes Smoothing & Out-of-Fold!
Replaces each category $c$ with the smoothed average target value $\bar{y}_c$ (e.g., phishing rate for that TLD or registrar).

**The Naive Target-Encoding Disaster (Target Leakage!)**:
If a rare registrar `"EvilReg"` appears **once** in `X_train` and happens to be phishing (`y=1`), naive mean encoding gives it `1.0`, while a benign single-row registrar gets `0.0`—allowing the model to **memorize training labels (`100%` train accuracy, terrible test accuracy)**!

**How Scikit-Learn's `TargetEncoder` Solves Both Overfitting & Leakage**:
1. **Empirical Bayes Smoothing (Shrinkage toward Global Mean)**: Blends the category mean $\bar{y}_c$ with the global training target mean $\bar{y}_{\text{global}}$ based on sample count $n_c$ and smoothing weight $m_{\text{smooth}}$:
   $$\hat{x}_c = \lambda(n_c)\,\bar{y}_c + \big(1 - \lambda(n_c)\big)\,\bar{y}_{\text{global}}, \qquad \lambda(n_c) = \frac{n_c}{n_c + m_{\text{smooth}}}$$
   - *Worked Calculation*: Suppose global phishing rate $\bar{y}_{\text{global}} = 0.50$, smoothing $m_{\text{smooth}} = 10$.
     - Rare category seen $n_c = 1$ time with $y=1$ ($\bar{y}_c = 1.0$): $\hat{x}_c = \frac{1}{11}(1.0) + \frac{10}{11}(0.50) = \mathbf{0.545}$ (pulled safely toward global mean!).
     - Frequent category `.xyz` seen $n_c = 100$ times with $90$ phishing ($\bar{y}_c = 0.90$): $\hat{x}_c = \frac{100}{110}(0.90) + \frac{10}{110}(0.50) = \mathbf{0.864}$ (trusts the strong evidence!).
2. **Internal Cross-Fitting (Out-of-Fold Encoding during `fit_transform`)**: When transforming `X_train` during `fit_transform(X_train, y_train)`, `TargetEncoder` splits `X_train` into `cv=5` internal folds: row $i$ in fold $k$ is encoded using category statistics computed **only from the other 4 folds**, so row $i$'s own label $y_i$ **never leaks into its own encoded feature**! During `.transform(X_test)`, it uses full smoothed statistics learned from all of `X_train`.

```python
from sklearn.preprocessing import TargetEncoder

# Built into sklearn >= 1.3! Automatically uses internal 5-fold cross-fitting + Empirical Bayes smoothing!
target_enc = TargetEncoder(smooth="auto", cv=5, target_type="binary")
X_train_enc = target_enc.fit_transform(X_train[["registrar"]], y_train)
X_test_enc = target_enc.transform(X_test[["registrar"]])
```

### 3. Feature Hashing (`FeatureHasher` — "The Hashing Trick")
Instead of building and storing a giant dictionary of $100{,}000$ category strings, apply a deterministic hash function $h(s) \bmod B$ into a fixed $B$-dimensional vector (e.g., $B = 128$), along with a sign hash $\xi(s) \in \{-1, +1\}$ (so collisions cancel out in expectation and preserve inner products unbiasedly!).

```python
from sklearn.feature_extraction import FeatureHasher

hasher = FeatureHasher(n_features=64, input_type="string")
X_hashed = hasher.transform([["godaddy"], ["namecheap"], ["bulletproof-xyz-host"]])
```
- *Pros*: $O(1)$ dictionary memory, works on **streaming / online data** with infinite unseen categories without refitting!
- *Cons*: **Hash collisions** (two unrelated categories can map to the same bucket—we observed `.xyz` and `paypal-verify-882.xyz` both hitting bucket `0` with opposite signs `+1` and `-1` when $B=8$!) and **loss of interpretability** (cannot invert bucket 42 back to category name).

### 4. Learned Embeddings (`nn.Embedding` — Deep Learning, Géron Ch. 14/15)
Instead of a sparse $10{,}000$-dim one-hot vector or random hashes, map each category integer ID $c \in \{0, \dots, K-1\}$ to a **trainable dense vector** $\mathbf{e}_c \in \mathbb{R}^d$ (say $d = 16$ or $32$) stored in a lookup matrix $\mathbf{E} \in \mathbb{R}^{K \times d}$ and updated via backpropagation! Similar registrars or TLDs automatically cluster together in embedding space.

---

## 7. Complete Worked Pipeline: Production Case Study 168 (With Missing WHOIS & Categorical TLDs)

In [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb), our seeded synthetic dataset has `0` missing values and 4 purely numeric features. Now suppose the bank upgrades Case Study 168 to live email logs containing:
- **Numeric features**: `url_length`, `digit_count`, `special_char_count`, `domain_age_days` (with **MNAR `NaN`s** when WHOIS privacy hides newly registered domains!)
- **Ordinal feature**: `tls_strength` $\in [\text{"none"}, \text{"tls1.2"}, \text{"tls1.3"}]$
- **Low-cardinality nominal**: `tld` $\in \{.\text{com}, .\text{org}, .\text{xyz}, .\text{top}, \dots\}$
- **High-cardinality nominal**: `registrar` ($5{,}000+$ unique registrars)

Here is the leak-free, production-ready Scikit-Learn preprocessing architecture combining everything from this module:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, TargetEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Domain age gets MNAR missingness indicator; other numerics get median + scaling
age_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# 2. Ordered TLS tier -> explicit order
ord_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="none")),
    ("ord", OrdinalEncoder(
        categories=[["none", "tls1.2", "tls1.3"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )),
])

# 3. Low-cardinality nominal TLD -> OneHot (group rare <15 occurrences, ignore unknowns)
cat_low_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("ohe", OneHotEncoder(min_frequency=15, handle_unknown="ignore", sparse_output=False)),
])

# 4. High-cardinality nominal registrar -> Out-of-fold smoothed TargetEncoder + scaling
cat_high_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("te", TargetEncoder(smooth="auto", cv=5, target_type="binary")),
    ("scaler", StandardScaler()),
])

preprocessor = ColumnTransformer([
    ("age", age_pipe, ["domain_age_days"]),
    ("num", num_pipe, ["url_length", "digit_count", "special_char_count"]),
    ("ord", ord_pipe, ["tls_strength"]),
    ("tld", cat_low_pipe, ["tld"]),
    ("reg", cat_high_pipe, ["registrar"]),
])

full_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
```

Notice what happens when you call `cross_val_score(full_pipeline, X_train, y_train, cv=5, scoring="f1")`:
Inside *each* of the 5 folds, `SimpleImputer` learns medians strictly from that fold's 80% training slice, `OneHotEncoder` learns seen TLDs strictly from that fold, `TargetEncoder` uses internal sub-folds so labels never leak, and `StandardScaler` computes $\mu, \sigma$ strictly on that training slice! Zero leakage, one `.joblib` export!

---

## 8. High-Probability Viva Questions & Model Answers (10 Questions)

1. **Distinguish MCAR, MAR, and MNAR with a phishing security example.**
   - *Answer*: MCAR is pure random loss (WHOIS API suffers random 2% server timeout across all domains). MAR depends on *other observed features* (`.tk` domains redact WHOIS more often than `.com`, predictable from observed `tld`). MNAR depends on the *missing value itself* (0-day phishing sites deliberately hide WHOIS age *because* they are brand-new—requiring `add_indicator=True`!).
2. **Why is `strategy="median"` preferred over `strategy="mean"` for `domain_age_days` or `median_income`?**
   - *Answer*: Both features are heavily right-skewed with extreme upper values (up to `9,489` days in Case Study 168). The arithmetic mean gets pulled upward by extreme outliers, whereas the median (`50th` percentile) resists outliers and represents a typical instance.
3. **Compare `SimpleImputer`, `KNNImputer`, and `IterativeImputer`. When can `KNNImputer` fail badly?**
   - *Answer*: `SimpleImputer` is univariate and $O(m \cdot n)$. `KNNImputer` uses Nan-Euclidean distances across all features to average the $k$ nearest rows, and `IterativeImputer` (MICE) trains chained regression models per column iteratively. `KNNImputer` fails badly if features are unscaled (large-scale columns dominate distance) or if $m$ is very large ($O(m^2)$ distance cost).
4. **Why shouldn't you use `OrdinalEncoder` on a nominal feature like `tld` or `ocean_proximity`?**
   - *Answer*: Mapping `".com" -> 0, ".org" -> 1, ".xyz" -> 2` injects artificial ordering and equal-spacing math (`0 < 1 < 2`, `0 + 2 = 2 * 1`). Linear models and distance-based models like KNN will misinterpret `.com` as closer to `.org` than `.xyz`.
5. **Explain the Dummy Variable Trap mathematically.**
   - *Answer*: Including an intercept column $\mathbf{1}$ alongside all $K$ one-hot columns creates exact linear dependence ($\mathbf{c}_0 = \sum_{j=1}^K \mathbf{c}_j$), making $\text{rank}(\mathbf{X}) < n + 1$ and $\det(\mathbf{X}^T \mathbf{X}) = 0$. Thus $(\mathbf{X}^T \mathbf{X})^{-1}$ does not exist and unregularized OLS weights are non-unique (shifting $\theta_0$ by $+c$ and every dummy weight by $-c$ leaves predictions unchanged). Fix via `drop="first"`, $L_2$ regularization, or SVD pseudoinverse.
6. **Why does Géron recommend `OneHotEncoder(handle_unknown="ignore")` over `pd.get_dummies()`?**
   - *Answer*: `pd.get_dummies()` is stateless—it generates columns based only on categories present in the input DataFrame, breaking production inference when categories are missing or unseen. `OneHotEncoder` stores `categories_` from `X_train`, guarantees identical output column alignment, and safely maps unseen categories to `[0, ..., 0]`.
7. **Why does `OneHotEncoder` return a SciPy sparse matrix by default (`sparse_output=True`)?**
   - *Answer*: With hundreds or thousands of categories, 99%+ of cells in a one-hot matrix are `0`. A CSR sparse matrix stores only nonzero coordinates and values, reducing memory usage by 100×–1000×.
8. **If you set `drop="first"` in `OneHotEncoder`, why is `handle_unknown="ignore"` dangerous?**
   - *Answer*: When `drop="first"` drops category 0 (say `.com`), `.com` is encoded as `[0, 0, ..., 0]`. If an unknown category `.museum` arrives with `handle_unknown="ignore"`, it is *also* encoded as `[0, 0, ..., 0]`—silently masquerading as `.com`!
9. **How does Scikit-Learn's `TargetEncoder` prevent target leakage during training?**
   - *Answer*: It uses two defenses: (1) **Empirical Bayes smoothing** pulling low-count category averages toward the global target mean $\bar{y}_{\text{global}}$, and (2) **internal $k$-fold cross-fitting** (`cv=5`), where each training sample's encoded value is computed using only the *other* folds' targets.
10. **When would you choose `FeatureHasher` over `TargetEncoder` or `OneHotEncoder`?**
    - *Answer*: In **online / streaming systems** with unbounded or rapidly growing categorical vocabularies (e.g., raw domain strings or ad IDs) where storing a growing category dictionary in RAM isn't feasible and fixed-memory stateless hashing ($O(1)$ lookup) is required—accepting minor hash collisions and loss of reversibility.
