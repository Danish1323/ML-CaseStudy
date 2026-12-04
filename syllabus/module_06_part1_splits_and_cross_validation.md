# Module VI (Part 1): Data Splitting, Cross-Validation & Hyperparameter Tuning

> **Syllabus Alignment**: *Module VI — Model Evaluation & Validation: Train/test split, cross-validation.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (O'Reilly, 2025), **Chapter 2: End-to-End Machine Learning Project** (Create a Test Set, pp. 57–62; Better Evaluation Using Cross-Validation, pp. 92–94; Fine-Tune Your Model, pp. 94–99) & **Chapter 1** (Testing and Validating, pp. 35–37).  
> **Case Study 168 Connection**: In [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb), we split the 1,000 URLs using `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` (800 train / 200 test), ran **5-fold Stratified Cross-Validation** strictly inside `X_train` using leak-free `StandardScaler` Pipelines, and reserved `X_test` for final unbiased comparison!

---

## 0. The Big Picture: Generalization Is Everything

A machine learning model is NOT rewarded for memorizing yesterday's URLs—it is judged entirely on **generalization**: how accurately it flags **brand-new, unseen links** arriving in tomorrow's bank customer emails!

### Analogy: The University Exam vs. Practice Workbook
Imagine two students preparing for a Machine Learning exam:
- **Student A** memorizes every question-and-answer pair from the 500-problem homework sheet verbatim. On the homework sheet, Student A scores **100%**. On the unseen final exam, Student A scores **58%**.
- **Student B** locks away 100 unseen mock exam problems in a sealed envelope, practices on the remaining 400 problems using 5 study rounds (each time testing on 80 problems held back from that round), tunes study habits based on those 5 rounds, and opens the sealed 100-problem exam **only once** at the very end!

In Machine Learning:
- **Checking `.score(X_train, y_train)`** is grading yourself on the homework you already memorized—a rookie error called **Training Optimism / Resubstitution Bias**.
- **Over-tuning directly on `X_test`** is peeking inside the sealed envelope 50 times until you memorize the test answers—known in Géron (Ch. 2, p. 57) as **Data Snooping Bias**!

---

## 1. The 3-Way Partition: Train, Validation & Holdout Test Sets

Why do serious ML workflows require **THREE** conceptual splits (Train, Validation/Dev, Test) instead of just two?

| Split | Typical Size | Role During Lifecycle | Who Touches It? |
| :--- | :---: | :--- | :--- |
| **Training Set** | **60–80%** | Fits internal model parameters ($\boldsymbol{\theta}$ in LR, splits in DT, stored points in KNN) | `.fit(X_train, y_train)` |
| **Validation (Dev) Set** | **10–20%** *(or K-Fold CV inside Train)* | Compares candidate models (`LR` vs `DT` vs `KNN`) & tunes hyperparameters (`k`, `max_depth`, `C`) | Model selection & tuning loops |
| **Test (Holdout) Set** | **15–20%** | Locked in a vault until the **very end** to measure unbiased generalization error of the final model | Evaluated **ONCE** before deployment |

### How Validation Data Leakage Corrupts Your Test Score
Suppose you try 100 values of `k`, `C`, and `max_depth` directly on `X_test`, and pick the winner because it scored `0.995` Test F1. Did you just discover a `0.995`-grade model? **No!** Even pure random noise fluctuations across 100 trials will make one combination look artificially lucky on those exact 200 test rows! Your reported Test F1 is now **optimistically biased**, and production accuracy will drop.

> **Géron's Golden Rule (Ch. 1, p. 36 & Ch. 2, p. 57)**: Put your brain's pattern-recognition ability on lockdown before inspecting the test set! Even *visually inspecting* test-set URLs during EDA can unconsciously bias your feature engineering (**Data Snooping Bias**).

---

## 2. Sampling Strategies & Avoiding Split Bugs

### 2.1 Pure Random Sampling vs. Stratified Sampling (`stratify=y`)

Suppose your bank's real inbox contains **900 Legitimate URLs (90%)** and **100 Phishing URLs (10%)**, and you take a random 20% test set of 200 URLs:
- Under pure random sampling (binomial draw), the number of phishing URLs in the test set has standard deviation $\sigma = \sqrt{200 \times 0.1 \times 0.9} \approx \mathbf{4.24}$ URLs! You could easily end up with only 12 phishing URLs (6%) or 29 phishing URLs (14.5%) purely by bad luck!
- Worse, if a tiny class has only 5% share, pure random splitting can yield noisy evaluation metrics or even zero samples of a rare subtype in one fold!

#### Solution: Stratified Sampling (`stratify=y`)
Divides the population into homogeneous subgroups called **strata** (here, class `0` and class `1`) and draws the exact right percentage from *each* stratum independently!

In Case Study 168:
- Full dataset: `500` Legitimate (`50.0%`), `500` Phishing (`50.0%`).
- `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)`:
  - `X_train`: `400` Legitimate + `400` Phishing = **800 rows** (exact 50/50!).
  - `X_test`: `100` Legitimate + `100` Phishing = **200 rows** (exact 50/50!).

#### What About Continuous Regression Targets? (Géron, Ch. 2, pp. 59–61)
For regression (e.g., predicting house prices from `median_income`), `y` is continuous—you can't stratify directly on unique floats! Instead, Géron creates temporary discrete bins via `pd.cut(df["median_income"], bins=[0., 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1, 2, 3, 4, 5])`, runs `train_test_split(..., stratify=income_cat)`, and then **drops the temporary `income_cat` column** so it doesn't leak into training!

---

### 2.2 Reproducible Test Sets Across Dataset Updates (ID Hashing)

What happens next month when your bank appends 500 newly reported URLs to `phishing_urls.csv` and you re-run `train_test_split(..., random_state=42)`?
- **Disaster!** Because the row count changed from `1,000` to `1,500`, `random_state=42` shuffles the whole array differently—meaning **~160 old test URLs suddenly land inside the new training set**! Over repeated iterations, your model eventually sees almost every old test point!

#### Géron's Production Fix: Hash Every Sample's Immutable Unique ID (Ch. 2, pp. 58–59)
Compute a deterministic 32-bit hash (e.g., `zlib.crc32`) of each row's unique immutable identifier (`url_id` or `sha256(url)`), and put an instance in the test set if and only if:
$$\text{crc32}(\text{id}) < \text{test\_ratio} \times 2^{32}$$
Because `crc32` depends *only* on that sample's own ID (never on dataset length or row order!), old test URLs **stay in the test set forever** even as millions of new URLs arrive!

#### Hand-Worked Example A: Deterministic ID-Hash Splitting
Let $2^{32} = 4,294,967,296$, so for a `20%` test cutoff, the threshold is $0.20 \times 2^{32} = \mathbf{858,993,459.2}$.

Let's hash 5 sample URL IDs using `zlib.crc32(uid.encode("utf-8"))`:

| Sample ID | Exact `crc32` Integer | Hash Ratio (`crc32 / 2^32`) | `< 0.20`? | Assigned Split |
| :--- | :---: | :---: | :---: | :---: |
| `url_101` | `21,737,710` | `0.0051` (`0.51%`) | **Yes** | **Test Set** |
| `url_102` | `2,554,519,892` | `0.5948` (`59.48%`) | No | **Train Set** |
| `url_103` | `4,014,330,306` | `0.9347` (`93.47%`) | No | **Train Set** |
| `url_104` | `1,898,005,601` | `0.4419` (`44.19%`) | No | **Train Set** |
| `url_105` | `103,183,607` | `0.0240` (`2.40%`) | **Yes** | **Test Set** |

If tomorrow we append `url_106`..`url_500`, `url_101` and `url_105` still hash to `0.0051` and `0.0240`—**zero leakage across future data drops**!

---

## 3. Cross-Validation (Making Every Training Sample Count!)

When your training set has only **800 URLs** (like Case Study 168), carving out a static 20% validation set (`160` rows) leaves only `640` rows for training AND makes validation scores wobble depending on which 160 rows landed in that single validation slice!

### 3.1 K-Fold Cross-Validation ("Musical Chairs Evaluation")

**K-Fold Cross-Validation** (Géron, Ch. 2, pp. 92–94; Ch. 3, pp. 111–112) solves both problems cleanly:
1. Split `X_train` (`800` rows) into **$K$ equal-sized folds** (typically $K = 5$ or $K = 10$; Case Study 168 uses `cv=5` $\implies$ `160` rows per fold).
2. Run **$K$ independent training & validation rounds**:
   - **Round 1**: Train on Folds `[2, 3, 4, 5]` (`640` rows) $\to$ Evaluate on Fold `1` (`160` rows) $\to$ score $s_1$.
   - **Round 2**: Train on Folds `[1, 3, 4, 5]` (`640` rows) $\to$ Evaluate on Fold `2` (`160` rows) $\to$ score $s_2$.
   - **Round 3**: Train on Folds `[1, 2, 4, 5]` (`640` rows) $\to$ Evaluate on Fold `3` (`160` rows) $\to$ score $s_3$.
   - **Round 4**: Train on Folds `[1, 2, 3, 5]` (`640` rows) $\to$ Evaluate on Fold `4` (`160` rows) $\to$ score $s_4$.
   - **Round 5**: Train on Folds `[1, 2, 3, 4]` (`640` rows) $\to$ Evaluate on Fold `5` (`160` rows) $\to$ score $s_5$.
3. Report **Mean CV Score $\pm$ Standard Deviation**: gives you BOTH an estimate of expected performance AND how sensitive/unstable the model is across data slices!
4. **Crucial Final Step**: Once cross-validation picks the winning architecture/hyperparameters, **retrain that model on ALL 100% of `X_train` (`800` rows)** before touching `X_test` (`200` rows)!

#### Case Study 168 Actual 5-Fold Stratified CV Scores (Verified on Our 800-Row Training Set!)
Notice how Scikit-Learn's `cross_val_score(clf, X_train, y_train, cv=5, scoring="f1")` runs **Stratified 5-Fold CV** automatically for classifiers (`160` rows per fold = `80` Legitimate + `80` Phishing in *every* fold!):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean CV F1 | Std Dev ($\pm$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9697` | `0.9634` | `0.9634` | `0.9750` | `0.9639` | **`0.9671`** | `0.0046` |
| **Decision Tree (`depth=4`)** | `0.9816` | `0.9630` | `0.9689` | `0.9571` | `0.9756` | **`0.9692`** | `0.0087` |
| **KNN (`k=7`)** | `1.0000` | `0.9877` | `0.9938` | `1.0000` | `0.9816` | **`0.9926`** | `0.0072` |
| **Soft Voting Ensemble** | `1.0000` | `0.9814` | `0.9877` | `0.9811` | `0.9816` | **`0.9863`** | `0.0072` |

Let's verify the Soft Voting Ensemble calculation by hand!
$$\mu_{\text{CV}} = \frac{1.0000 + 0.9814 + 0.9877 + 0.9811 + 0.9816}{5} = \frac{4.9318}{5} = \mathbf{0.98636 \approx 0.9863}$$
*(Note: slight `0.0001` rounding comes from unrounded fold F1s!)*
Squared deviations from `0.98636`:
$$(+0.01364)^2 + (-0.00496)^2 + (+0.00134)^2 + (-0.00526)^2 + (-0.00476)^2 = 0.000263$$
$$\sigma_{\text{CV}} = \sqrt{\frac{0.000263}{5}} = \sqrt{0.0000526} \approx \mathbf{0.0072}$$
Look at that diagnostic power: **Logistic Regression has the lowest variance** ($\sigma = 0.0046$, ultra-stable across folds), while **Decision Tree has the highest variance** ($\sigma = 0.0087$, nearly double LR's variance because tree splits jump when rows shift)!

---

### 3.2 Hand-Worked Example B: Tracing Stratified 5-Fold CV & Why Scaling Before CV Leaks

Suppose we have a **sorted 10-URL training slice** where the first 5 URLs are Legitimate (`0`) and the next 5 are Phishing (`1`):
`indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`, `y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]`.

- **Trap with `KFold(n_splits=5, shuffle=False)`**:
  - Fold 1 validation = `[0, 1]` (`y = [0, 0]` — **0% phishing!** F1 = undefined / `0.0`!)
  - Fold 2 validation = `[2, 3]` (`y = [0, 0]` — **0% phishing!**)
  - Fold 3 validation = `[4, 5]` (`y = [0, 1]` — 50% phishing)
  - Fold 4 & 5 validation = `[6, 7]` & `[8, 9]` (**100% phishing!**)
  - Every fold measures a totally skewed world!
- **Exact Partition with `StratifiedKFold(n_splits=5)`**:
  Pairs 1 sample from class `0` and 1 sample from class `1` into every validation fold:
  - **Fold 1**: Val = `{0 (y=0), 5 (y=1)}`, Train = `{1,2,3,4, 6,7,8,9}` (`50/50` ratio preserved!)
  - **Fold 2**: Val = `{1 (y=0), 6 (y=1)}`, Train = `{0,2,3,4, 5,7,8,9}` (`50/50` ratio preserved!)
  - **Fold 3**: Val = `{2 (y=0), 7 (y=1)}`, Train = `{0,1,3,4, 5,6,8,9}` (`50/50` ratio preserved!)
  - **Fold 4**: Val = `{3 (y=0), 8 (y=1)}`, Train = `{0,1,2,4, 5,6,7,9}` (`50/50` ratio preserved!)
  - **Fold 5**: Val = `{4 (y=0), 9 (y=1)}`, Train = `{0,1,2,3, 5,6,7,8}` (`50/50` ratio preserved!)

#### Why Scaling *Before* CV Causes Leakage (With Concrete Numbers!)
Suppose you have 5 training URLs with `domain_age_days = [100, 150, 200, 250, 9300]` (`mean = 2000`, `std = 3650.2`). Notice one extreme legitimate bank domain `9300` (e.g., `paypal.com`).

- **WRONG Way (Data Leakage!)**: Scale all 5 rows *before* 5-fold CV!
  - Even when `9300` sits inside the **held-out validation fold**, the remaining 4 training rows `[100, 150, 200, 250]` were standardized using `mean = 2000` and `std = 3650.2`!
  - Their scaled values become `[-0.52, -0.51, -0.49, -0.48]`—all squished together within `0.04` units because the validation outlier `9300` inflated $\sigma$!
- **RIGHT Way (`make_pipeline(StandardScaler(), model)`)**: Inside that fold, `StandardScaler` fits **ONLY on `[100, 150, 200, 250]`** (`mean = 175`, `std = 55.90`)!
  - Training values become `[-1.34, -0.45, +0.45, +1.34]` cleanly spread out, and when `9300` arrives at validation predict time, it gets transformed to **`+163.2`** (screaming *"massive outlier compared to training fold!"*)—with **zero peeking** at validation distribution!

---

### 3.3 Diagnosing Overfitting vs. Underfitting via Learning & Validation Curves

How do you know *why* a model's 5-fold CV score isn't higher—should you collect **more data**, add **more features**, or **regularize more**? Plot **Learning Curves** (Géron, Ch. 4, pp. 154–159):

| Diagnostic Pattern (`learning_curve`) | Training Score | Validation CV Score | Diagnosis | Actionable Fix |
| :--- | :---: | :---: | :--- | :--- |
| **Both curves plateau low & close together** | Low (e.g. `0.78`) | Low (e.g. `0.76`) | **Underfitting (High Bias)** | More data **WON'T help!** Use stronger model, polynomial features, or lower regularization (`↑ C`, `↑ max_depth`). |
| **Large persistent gap between curves** | Very High (`1.00`) | Lower (`0.89`) | **Overfitting (High Variance)** | **Collect more training data**, or strengthen regularization (`↓ C`, `↓ max_depth`, `↑ min_samples_leaf`, drop noisy features). |
| **Healthy Case Study 168 Ensemble** | High (`~0.992`) | High (`0.9863`) | **Well-Balanced Bias/Variance** | Narrow gap (`< 0.01`), strong generalization (`0.9901` Test F1). |

- **`validation_curve`**: Sweeps *one* hyperparameter (e.g., `max_depth = 1..12` or `k = 1..25`) while plotting Train CV F1 vs Validation CV F1—Pinpoints the exact U-shaped sweet spot before overfitting diverges!

---

### 3.3 The 5 Specialized Cross-Validation Splitters (Know When Each Is Mandatory!)

| CV Strategy | Scikit-Learn Class | When to Use It & Why |
| :--- | :--- | :--- |
| **1. Standard K-Fold** | `KFold(n_splits=5, shuffle=True, random_state=42)` | Regression or balanced IID tabular data. *(Careful: `shuffle=False` by default—if CSV rows are sorted by label, Fold 1 gets all `0`s and Fold 5 gets all `1`s!)* |
| **2. Stratified K-Fold** | `StratifiedKFold(n_splits=5)` *(default for classifiers in `cross_val_score`!)* | Classification—especially imbalanced classes! Preserves exact class ratio in every single fold. |
| **3. Leave-One-Out (LOOCV)** | `LeaveOneOut()` ($K = m$) | Tiny datasets ($m < 100$) where every single sample is precious. Trains $m$ models on $m-1$ rows each—very slow for large $m$ and often suffers **high variance** across test errors! |
| **4. Group K-Fold** | `GroupKFold(n_splits=5)` / `StratifiedGroupKFold` | **Multiple rows belong to the same entity** (same user, hospital patient, or root domain like 20 URLs from `chase-verify.xyz`). Guarantees all URLs from one domain stay strictly together in train OR validation so the model can't cheat by recognizing domain quirks! |
| **5. Time-Series Split** | `TimeSeriesSplit(n_splits=5)` | **Time-ordered data** (stocks, daily phishing campaigns, server logs). **NEVER randomly shuffle time series!** Random CV lets the model train on Friday to predict Wednesday (**future leakage**!). `TimeSeriesSplit` uses expanding chronological windows: Train `[Jan]` $\to$ Val `[Feb]`, Train `[Jan–Feb]` $\to$ Val `[Mar]`, etc. |

#### Nested Cross-Validation (Level 100 Exam Bonus!)
If you use 5-fold CV to tune hyperparameters (`GridSearchCV`), the winning CV score itself is slightly optimistically biased because you selected the maximum of 50 candidates! To get an **unbiased estimate of the whole tuning procedure** on small datasets (without touching a final test set yet), run **Nested CV**: an outer 5-fold CV loop for evaluation wrapping an inner 3-fold `GridSearchCV` loop for hyperparameter selection!

---

## 4. Hyperparameter Tuning: Grid Search vs. Randomized Search vs. Bayesian

Parameters (like Logistic Regression $\boldsymbol{\theta}$ or Tree split thresholds) are learned *automatically by `.fit()`*. **Hyperparameters** (like `C`, `n_neighbors`, `max_depth`, `min_samples_leaf`) must be chosen *before* training begins!

### 4.1 `GridSearchCV` (Exhaustive Cartesian Product)
Tests **every possible combination** of listed hyperparameter values across $K$ folds.
- Example: Tuning a `Pipeline` containing `KNeighborsClassifier`:
  - `kneighborsclassifier__n_neighbors`: `[3, 5, 7, 9, 11]` (5 values)
  - `kneighborsclassifier__weights`: `['uniform', 'distance']` (2 values)
  - `kneighborsclassifier__p`: `[1, 2]` (2 values)
  - Total combinations $= 5 \times 2 \times 2 = 20$. With `cv=5`, total model fits $= 20 \times 5 = \mathbf{100\text{ fits}}$ (plus 1 final `refit=True` fit on all 800 training rows = **101 fits**!).
- **Verdict**: Great when search space is small ($\le 30–50$ combinations). Explodes exponentially (**curse of dimensionality**) if you tune 6 hyperparameters with 5 values each ($5^6 \times 5 = 78,125$ fits!).

### 4.2 `RandomizedSearchCV` (Why Random Beats a Grid! — Bergstra & Bengio, 2012)
Instead of testing a rigid grid, `RandomizedSearchCV` samples `n_iter` combinations from probability distributions (`scipy.stats.randint`, `loguniform`).

#### Hand-Worked Mathematical Proof Why Random Search Beats Grid Search:
Suppose you have a fixed budget of **16 evaluations** across two hyperparameters: `C` (crucial!) and `tol` (almost irrelevant!).
- **`GridSearchCV` (4 × 4 grid)**: Tests only **4 distinct values of `C`**, repeating each 4 times across irrelevant `tol` values!
- **`RandomizedSearchCV` (`n_iter=16`)**: Evaluates **16 completely distinct values of `C`**, increasing your chance of landing near the sweet spot by **4×** for the exact same compute budget!
- Plus, using `loguniform(1e-3, 1e3)` explores across orders of magnitude (`0.001, 0.01, 0.1, 1, 10, 100, 1000`) smoothly!

### 4.3 Halving & Bayesian Search (Géron, Ch. 2, p. 97)
- **`HalvingGridSearchCV` / `HalvingRandomSearchCV`** (Successive Halving): Evaluates many candidate hyperparameter sets on a tiny data budget first (e.g., `1/9` of rows), drops the bottom two-thirds, and promotes only surviving finalists to 3× more data ("tournament bracket"). Saves massive time on huge datasets!
- **Bayesian Optimization (Optuna / Scikit-Optimize)**: Builds a probabilistic surrogate model (Tree-structured Parzen Estimator / Gaussian Process) mapping `hyperparameters -> CV F1` from past trials so each next trial balances *exploration* (uncertain parameter spaces) and *exploitation* (refining near previous winners).

#### Hyperparameter Tuning Method Comparison

| Tuner | Search Strategy | Budget Needed | Handles Conditional Params? | Best Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **`GridSearchCV`** | Exhaustive Cartesian grid | High ($O(\prod v_j)$) | Poorly | Tiny grids ($\le 40$ combos) |
| **`RandomizedSearchCV`** | Independent random draws | Flexible (`n_iter`) | Partially | **Default go-to** for 3–8 continuous/discrete params |
| **`HalvingRandomSearchCV`** | Tournament elimination | Very fast | Partially | Huge datasets ($> 50,000$ rows) |
| **Optuna (Bayesian)** | Sequential surrogate model | Smartest (`~30–80` trials) | **Yes** | Deep Neural Nets, XGBoost, LightGBM |

#### Quick Nested CV Pattern (Unbiased Tuning Benchmark)
```python
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
# Inner loop picks best k on 4/5 of training data; outer loop evaluates unbiased generalization!
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf = GridSearchCV(knn_pipe, {"knn__n_neighbors": [3, 5, 7, 9, 11]}, cv=inner_cv, scoring="f1")
nested_scores = cross_val_score(clf, X_train, y_train, cv=outer_cv, scoring="f1")
print(f"Nested CV F1: {nested_scores.mean():.4f} +/- {nested_scores.std():.4f}")
```

---

## 5. Full Runnable Scikit-Learn Pipeline & Hyperparameter Search (Case Study 168)

```python
import zlib
import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

df = pd.read_csv("data/phishing_urls.csv")
feature_cols = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X, y = df[feature_cols], df["is_phishing"]

# 1. Deterministic ID-hash split demonstration (safe across future data appends)
def is_test_id(identifier: str, test_ratio: float = 0.20) -> bool:
    return zlib.crc32(identifier.encode("utf-8")) < test_ratio * (2**32)

# 2. Stratified 80/20 Train/Test split (exact Case Study 168 setup)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 3. Leak-free Stratified 5-Fold CV using Pipeline (double-underscore syntax!)
knn_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4. Validation Curve over max_depth to diagnose bias/variance
depths = [1, 2, 3, 4, 6, 8, 12]
tr_scores, val_scores = validation_curve(
    DecisionTreeClassifier(random_state=42),
    X_train, y_train, param_name="max_depth", param_range=depths, cv=cv, scoring="f1"
)
for d, tr_m, val_m in zip(depths, tr_scores.mean(axis=1), val_scores.mean(axis=1)):
    print(f"DT max_depth={d:2d} | Train F1={tr_m:.4f} | Val CV F1={val_m:.4f} | Gap={tr_m-val_m:+.4f}")

# 5. GridSearchCV for KNN
param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9, 11],
    "knn__weights": ["uniform", "distance"],
    "knn__p": [1, 2],  # 1=Manhattan, 2=Euclidean
}
grid = GridSearchCV(knn_pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
grid.fit(X_train, y_train)
print("GridSearch Best Params:", grid.best_params_)
print(f"GridSearch Best 5-Fold Train CV F1: {grid.best_score_:.4f}")

# 5. RandomizedSearchCV for Logistic Regression C (log-uniform exploration)
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=1000, random_state=42)),
])
param_dist = {
    "lr__C": loguniform(1e-3, 1e2),
    "lr__solver": ["lbfgs", "liblinear"],
}
rnd = RandomizedSearchCV(
    lr_pipe, param_dist, n_iter=20, cv=cv, scoring="f1", random_state=42, n_jobs=-1
)
rnd.fit(X_train, y_train)
print("RandomSearch Best LR Params:", rnd.best_params_, f"| CV F1={rnd.best_score_:.4f}")

# 6. Final UNLOCK of X_test (evaluated ONCE at the end!)
print(f"Final Tuned KNN Test F1: {f1_score(y_test, grid.best_estimator_.predict(X_test)):.4f}")
```

---

## 6. Common Pitfalls & Exam Traps

1. **Preprocessing Leakage Outside CV**: Fitting `StandardScaler`, `SimpleImputer`, `SMOTE`, or `SelectKBest` on `X_train` *before* passing it to `cross_val_score` leaks validation-fold statistics into training folds! Always put *every* data-dependent step inside `Pipeline`.
2. **Oversampling (`SMOTE`) Before Cross-Validation**: One of the worst data-science blunders! If you synthesize duplicate minority samples *before* CV, near-identical synthetic clones end up in BOTH training and validation folds—producing fake `0.99` CV scores! Use `imblearn.pipeline.Pipeline` so resampling happens strictly inside each training fold!
3. **Forgetting `shuffle=True` in `KFold`**: `KFold(n_splits=5)` defaults to `shuffle=False`! If a dataset isn't shuffled (say first 500 rows are `0` and last 500 are `1`), Fold 1 validation sees only `0`s while training sees mostly `1`s! (`StratifiedKFold` avoids single-class folds, and `generate_dataset.py` already shuffled rows, yet `shuffle=True` is great defensive practice.)
4. **Comparing Models on `Test Accuracy` Repeatedly to Pick Winners**: Every time you choose a model or hyperparameter using `X_test`, `X_test` silently stops being a test set and becomes a validation set! Use `cross_val_score` on `X_train` for selection; touch `X_test` once.
5. **Shuffling Time-Series Data in `train_test_split`**: If predicting tomorrow's phishing wave from temporal trends, random splitting mixes future campaigns into training, giving unrealistically optimistic offline scores that crash in production.
6. **Typo in Pipeline Parameter Grid Names**: Using `'n_neighbors'` instead of `'knn__n_neighbors'` inside `GridSearchCV(knn_pipe, ...)` raises `ValueError: Invalid parameter`. Remember the **double underscore `__`** (`stepname__paramname`)!

---

## 7. Tough External Examiner Viva Q&As (Module VI — Part 1)

### Q1. Why did you run `cross_val_score` ONLY on `(X_train, y_train)` (800 rows) instead of the full 1,000-row dataset `(X, y)`?
**Answer**: Running CV on all 1,000 rows to select models/hyperparameters and then reporting Test F1 on 200 rows from that same dataset means the test rows already participated in model selection (**data leakage**). Keeping 200 rows strictly locked away in `(X_test, y_test)` and running 5-fold CV exclusively on the 800 training rows gives us *both* reliable fold-averaged validation (`CV F1`) and an uncontaminated final benchmark (`Test F1`).

### Q2. Notice that for `KNN (k=7)`, 5-Fold Train CV F1 was `0.9926`, while the Soft Voting Ensemble CV F1 was `0.9863`. Does that mean KNN overfitted or Ensemble failed?
**Answer**: Neither! Each individual model in the 5-fold CV sees 640 training rows (`4/5` of 800), and on 640 rows KNN's local boundaries scored slightly higher than LR (`0.9671`) + DT (`0.9692`), pulling the soft average slightly (`0.9863`). On the untouched 200-sample holdout test set (trained on all 800 rows), the **Soft Voting Ensemble matched KNN at `0.9901` Test F1 (`100%` Recall, `98.04%` Precision)** while providing smooth probability calibration and variance protection against single-estimator blind spots!

### Q3. What is the difference between `KFold` and `StratifiedKFold`, and which one does `cross_val_score(clf, X, y, cv=5)` actually run?
**Answer**: `KFold` splits samples into $K$ folds purely by index/shuffle without checking target labels $y$, risking skewed class ratios per fold. `StratifiedKFold` ensures every fold keeps the exact class proportions of $y$. Whenever the estimator is a classifier (`is_classifier(clf)`) and `cv` is an integer (`cv=5`), Scikit-Learn's `cross_val_score` **automatically uses `StratifiedKFold`**!

### Q4. Why does `cross_val_score` default to negative errors (`scoring="neg_mean_squared_error"`) for regression loss metrics?
**Answer**: Scikit-Learn follows a universal **utility-maximization convention** (*"greater is better"*) across `cross_val_score`, `GridSearchCV`, and `RandomizedSearchCV`. Because MSE and Log Loss are errors where *smaller* is better, Scikit-Learn negates them (`neg_mean_squared_error`, `neg_log_loss`) so `.best_score_` and `argmax` work consistently for every metric!

### Q5. When `GridSearchCV(..., refit=True)` finishes, what model is stored in `grid.best_estimator_`?
**Answer**: After finding the winning hyperparameters via $K$-fold cross-validation, `refit=True` (the default) automatically trains a **fresh clone of the winning pipeline on ALL 100% of `X_train` and `y_train`** (`800` rows, not just `640`!), storing it in `grid.best_estimator_` ready for `.predict(X_test)`.

### Q6. Explain why `RandomizedSearchCV` is mathematically preferred over `GridSearchCV` when tuning 5+ hyperparameters.
**Answer**: First, a grid scales exponentially ($m^d$ fits—curse of dimensionality). Second, as Bergstra & Bengio (2012) showed, real ML models usually depend strongly on only 1–2 hyperparameters (`learning_rate`, `C`) and weakly on others. A $4^4 = 256$-point grid only inspects **4 values** of the crucial hyperparameter, whereas 256 random samples inspect **256 distinct values** of every parameter simultaneously!

### Q7. Suppose each sample in a phishing dataset is a URL, and 30 rows are just slight query variations (`?id=1`, `?id=2`, ...) of the exact same malicious domain `evil-bank.xyz`. What goes wrong with `StratifiedKFold`, and how do you fix it?
**Answer**: With standard `StratifiedKFold`, 24 variations of `evil-bank.xyz` land in training folds and 6 land in validation! The classifier simply memorizes `url_length` / `domain_age_days` of `evil-bank.xyz` and gets inflated accuracy that fails on *new* unseen domains. **Fix**: Use **`StratifiedGroupKFold`** with `groups=registered_domain` so all URLs sharing a domain stay strictly in train OR strictly in validation!

### Q8. What is the Bias–Variance trade-off in choosing $K$ for K-Fold Cross-Validation (`K=2` vs `K=5` vs `K=N` Leave-One-Out)?
**Answer**:
- **Small $K$ (e.g., $K=2$)**: Each training fold only gets 50% of the data $\implies$ model underperforms slightly $\implies$ **Pessimistically Biased** error estimate, low compute.
- **Large $K$ ($K = N$, LOOCV)**: Each model trains on $N-1$ samples ($\approx$ zero bias!), **but** all $N$ training sets share $N-2$ identical points, making fold errors **highly positively correlated**—leading to **higher variance** in the final mean estimate (plus $N\times$ compute!).
- **$K = 5$ or $10$**: Empirical sweet spot balancing low bias, moderate variance, and fast runtime!

### Q9. Why can't you evaluate a clustering model using `cross_val_score(KMeans(n_clusters=3), X, y_labels)` directly for unsupervised hyperparameter tuning?
**Answer**: In pure unsupervised clustering, you have **no ground-truth `y`**! Furthermore, K-Means cluster IDs (`0, 1, 2`) are arbitrary permutations across runs (`Cluster 0` in Fold 1 might correspond to `Cluster 2` in Fold 2!). Instead, cluster quality is evaluated using internal metrics like **Silhouette Score** or **BIC/AIC** (Module VII).

### Q10. Why did Géron recommend CRC32 ID hashing over `train_test_split(..., random_state=42)` for production pipelines?
**Answer**: Because `train_test_split` splits based on array index position after shuffling the full dataset. The moment new rows are appended or deleted, the index positions shift and previously held-out test instances leak into the new training set. ID hashing assigns each instance permanently based solely on its immutable unique ID, guaranteeing zero test leakage across future data refreshes.
