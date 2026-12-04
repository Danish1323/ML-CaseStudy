# Module II (Part 2): Pandas, Matplotlib & Scikit-Learn Architecture

> **Syllabus Alignment**: *Module II — ML Libraries and Packages: Pandas, Matplotlib, Scikit-Learn, importing, package structure.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (O'Reilly, 2025), **Chapter 2: End-to-End Machine Learning Project** (pp. 52–93) — [Hands on ml.pdf](file:///Users/danishshaikh1423/ML%20Case%20Study/Hands%20on%20ml.pdf).  
> **Case Study 168 Connection**: [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb), [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py), and [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py).

---

## 1. Pandas: Tabular Data Wrangling (Level 0 → Level 100)

### Level 0: The "Excel Spreadsheet on Rocket Fuel" Analogy
If **NumPy** is a blazing-fast raw calculator for uniform numbers (`float64` matrices without column headers), **Pandas** is a programmable relational database + Excel table right inside Python. It gives your columns human names (`"url_length"`, `"domain_age_days"`), gives rows meaningful labels (`Index`), mixes string columns alongside integers/booleans/timestamps, and performs SQL-like joins and aggregations in milliseconds.

### Level 50: Core Data Structures & Automatic Index Alignment
1. **`pd.Series`**: A labeled 1D array (`df["url_length"]`). Under the hood, it pairs a **1D array** (`.to_numpy()`) with an **`Index`** object.
2. **`pd.DataFrame`**: A 2D table mapping column names $\to$ `Series` sharing one synchronized row **`Index`** (`.index`, `.columns`, `.dtypes`).

#### Level 100 Superpower (and Trap): Automatic Index Alignment
Unlike NumPy (which adds arrays by *integer position*), Pandas aligns arithmetic by **Index label**!
```python
import pandas as pd
s1 = pd.Series([10, 20], index=["url_a", "url_b"])
s2 = pd.Series([5, 100], index=["url_b", "url_c"])
print(s1 + s2)
# url_a     NaN   (missing in s2!)
# url_b    25.0   (20 + 5 matched by label 'url_b'!)
# url_c     NaN   (missing in s1!)
```
*Why this matters in Scikit-Learn*: Always verify row indices align (or call `.reset_index(drop=True)`) before concatenating DataFrames horizontally (`pd.concat([X, y], axis=1)`), or Pandas will insert `NaN` rows!

---

### Essential Inspection Toolkit (Verified on Case Study 168!)
Running these 5 inspection commands on [data/phishing_urls.csv](file:///Users/danishshaikh1423/ML%20Case%20Study/data/phishing_urls.csv) gives immediate ground truth before writing any ML code:

```python
import pandas as pd

df = pd.read_csv("data/phishing_urls.csv")
df.head(5)                  # First 5 rows
df.info()                   # (1000, 6): url is `str` (Pandas 3.x), 5 numeric int64 cols, 0 nulls
df.describe().round(2)      # Summary stats across all 1,000 rows
df.isnull().sum()           # All 0s (clean dataset)
df["is_phishing"].value_counts(normalize=True)   # 1: 0.500, 0: 0.500 (exact 50/50 balance)
```

| Statistic (1,000 URLs) | `url_length` | `digit_count` | `special_char_count` | `domain_age_days` |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Mean (± Std)** | `63.81 ± 26.98` | `6.78 ± 6.47` | `12.04 ± 4.75` | `2262.87 ± 2917.03` |
| **Min / Median / Max** | `17 / 57 / 124` | `0 / 4 / 22` | `5 / 10 / 23` | `1 / 247 / 9489` |
| **Legitimate Mean (`0`)** | `50.82` | `2.33` | `9.29` | **`4246.91`** |
| **Phishing Mean (`1`)** | **`76.80`** | **`11.22`** | **`14.79`** | **`278.84`** |

---

### Selecting Data: `.loc` vs. `.iloc` vs. `.at` vs. Copy-on-Write (CoW)

| Accessor | Lookup Mode | Slice End Behavior | Speed & Best Use |
| :--- | :--- | :--- | :--- |
| **`.loc[rows, cols]`** | **Label-based** (index names & col names) | **INCLUSIVE** of end (`0:4` returns **5** rows!) | Filtering with boolean masks & column names |
| **`.iloc[r_pos, c_pos]`** | **0-based integer position** | **EXCLUSIVE** of end (`0:5` returns **5** rows: `0..4`) | Positional slicing (`df.iloc[:10, :4]`) |
| **`.at` / `.iat`** | Scalar label / scalar position | Single cell only | Ultra-fast scalar read/write inside rare tight loops |

#### Level 100 Pandas 3.x Behavior: Copy-on-Write (CoW) & `ChainedAssignmentError`
In Pandas 2.x (optional) and **Pandas 3.0+ (enforced by default in our `.venv` `pandas==3.1.2`)**, **every intermediate slice or column selection behaves as a Copy** on write:
```python
# ❌ FAILS in Pandas 3.x with ChainedAssignmentError (and silently does NOTHING!):
df[df["is_phishing"] == 1]["url_length"] = 999

# ✅ CORRECT single-step assignment via .loc:
df.loc[df["is_phishing"] == 1, "url_length"] = 999
```

---

### Vectorized String Regex Extraction & `groupby()` (Case Study 168 Exact Logic!)
Never loop row-by-row with `df.iterrows()` (Python loop overhead makes `iterrows()` **50–100× slower** than C/vectorized Pandas methods!). Look at how [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py) and [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) extract lexical features cleanly:

```python
df["url_length"]         = df["url"].str.len()
df["digit_count"]        = df["url"].str.count(r"\d")
df["special_char_count"] = df["url"].str.count(r"[^a-zA-Z0-9]")

# Split-Apply-Combine Aggregation:
summary = df.groupby("is_phishing")[["url_length", "digit_count", "domain_age_days"]].agg(["mean", "median"])
```

#### Worked Character-by-Character Regex Trace (`Row 0` of `phishing_urls.csv`)
Take `url = "http://chase-auth.net/go?u=470"` (`is_phishing = 1`, `domain_age_days = 69`):
1. `str.len()` $\implies$ **`30`** total characters.
2. `str.count(r"\d")` (`\d` matches ASCII digits `0–9`) $\implies$ `4`, `7`, `0` $\implies$ **`3` digits**.
3. `str.count(r"[^a-zA-Z0-9]")` (`^` inside `[...]` negates the character class—matching every non-alphanumeric symbol) $\implies$ `:`, `/`, `/`, `-`, `.`, `/`, `?`, `=` $\implies$ **`8` special characters**.
*(Quick sanity check: `19` letters + `3` digits + `8` special chars = `30` total length! Notice also that in [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py), `sum(not ch.isalnum() for ch in url)` computes the exact same definition for ASCII URLs without regex overhead on a single string!)*

### Merging, Missing Values & Memory Optimization (`memory_usage(deep=True)`)
In real banking pipelines, URL text lives in one table (`email_clicks.csv`) and WHOIS registration lives in another (`whois_cache.csv`):
- **SQL-style Joins (`pd.merge`)**: `pd.merge(clicks_df, whois_df, on="domain", how="left")` (use `how="left"` so uncached domains stay as `NaN` for `SimpleImputer` instead of silently dropping phishing alerts!).
- **Missing Values Check**: `df.isna().sum()`, `df.dropna(subset=["domain_age_days"])`, or `df["domain_age_days"].fillna(df["domain_age_days"].median())` (though in production ML, prefer `SimpleImputer` inside a `Pipeline` so the median is learned strictly on `X_train`!).
- **Memory Downcasting on Case Study 168 (Verified!)**:
  By default, Pandas reads the 5 integer columns of `phishing_urls.csv` as `int64` (`8` bytes/value = `111,940` total bytes including string storage). Downcasting via `pd.to_numeric(col, downcast="integer")` converts `url_length`, `digit_count`, `special_char_count`, and `is_phishing` (`int64 -> int8`) and `domain_age_days` (`int64 -> int16`), shrinking total DataFrame RAM from **`111,940` bytes down to `77,940` bytes**—an **85% RAM cut** across the numeric columns (`40,000 B -> 6,000 B`)! And for low-cardinality repeated text columns (like `"TLD"` = `.com`, `.xyz`, `.top`), `.astype("category")` stores integer codes instead of duplicate strings!

### Clean Method Chaining: `.query()`, `.assign()`, and `.pipe()`
Instead of creating 6 temporary intermediate DataFrames (`df1`, `df2`, `df3`...), senior data engineers chain transformations cleanly:
```python
clean_summary = (
    pd.read_csv("data/phishing_urls.csv")
    .query("domain_age_days < 365")
    .assign(digit_density=lambda d: d["digit_count"] / d["url_length"])
    .groupby("is_phishing")[["url_length", "digit_density"]]
    .mean()
    .round(4)
)
```

---

## 2. Matplotlib & Seaborn: Visualization Architecture (Level 0 → Level 100)

### Level 0 → Level 100: Matplotlib's 3-Layer Stack
Why does Matplotlib have both `plt.plot()` AND `fig, ax = plt.subplots()`? Because Matplotlib sits on a **3-tier architecture**:
1. **Backend Layer** (`FigureCanvas`): Handles low-level pixel rasterization/vector output (PNG, PDF, SVG, Jupyter inline, GUI windows).
2. **Artist Layer** (`Figure` $\supset$ `Axes` $\supset$ `Axis` $\supset$ `Line2D`, `Rectangle`, `Text`): Every visible ink stroke on screen is an `Artist` object living inside an `Axes` inside a `Figure`.
3. **Scripting vs. Object-Oriented (OO) Interface**:
   - **State-Based Pyplot (`plt.hist(...)`)**: Implicitly tracks a hidden *"current figure / current axes"*. Great for quick 1-panel exploration, **terrible for multi-panel reports** where plots accidentally overwrite each other!
   - **Object-Oriented API (`fig, axes = plt.subplots(...)`)**: You hold explicit Python handles to `fig` (the whole canvas) and every `ax` (each subplot)—used throughout Géron (2025) and [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb)!

```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = pd.read_csv("data/phishing_urls.csv")
features = ["url_length", "digit_count", "special_char_count", "domain_age_days"]

# Object-Oriented 2x2 EDA Histogram Grid (Matches Case Study 168!)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, col in zip(axes.ravel(), features):  # .ravel() flattens 2x2 Axes grid to 1D!
    sns.histplot(
        data=df, x=col, hue="is_phishing", bins=25, kde=True,
        ax=ax, palette={0: "#2a9d8f", 1: "#e63946"}, alpha=0.55
    )
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.grid(alpha=0.25)

fig.suptitle("Case Study 168: Feature Distributions by Class", fontsize=14, fontweight="bold")
fig.tight_layout()
# fig.savefig("eda_distributions.png", dpi=300, bbox_inches="tight")
```

> **Exam Tip**: Notice how `axes.ravel()` converts a `(2, 2)` NumPy array of Matplotlib `Axes` objects into a 1D iterator of length 4—a direct link between Part 1 (NumPy) and Part 2 (Matplotlib)!

### Level 100 Publication Polish & Server Memory Safety
- **Saving crisp graphics**: Always export with `fig.savefig("plot.png", dpi=300, bbox_inches="tight")` (`dpi=300` prevents blurry slides; `bbox_inches="tight"` stops long axis labels from clipping!).
- **Memory leak prevention in scripts/servers**: When generating hundreds of Matplotlib charts inside a loop or web server, Matplotlib keeps every `Figure` alive in memory until closed! Always call **`plt.close(fig)`** right after saving or rendering to avoid slow RAM exhaustion.
- **Direct annotations over cluttered legends**: Use `ax.annotate("Overfitting Gap", xy=(...), xytext=(...), arrowprops=...)` or `ax.bar_label(bars, fmt="%.4f")` (used in `phishing_url_detection.ipynb`!) so examiners read numbers instantly.

### Chart Selection Cheat Sheet for ML Workflows

| Analytical Question | Best Matplotlib / Seaborn Plot | Key Visual Insight Revealed |
| :--- | :--- | :--- |
| Shape, skew & multimodality of 1 numeric variable | `sns.histplot(..., kde=True)` / `ax.boxplot()` | Right-tail skew (`domain_age_days`), clipped/capped targets |
| Relationship between 2 continuous features | `ax.scatter(x, y, alpha=0.4, c=target)` | Non-linear clusters, class overlap zones, outliers |
| Linear correlations across all $d$ features | `sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")` | Strong predictors (`digit_count: +0.69`, `domain_age_days: -0.68`) + multicollinearity |
| Comparing Test F1 across 4 candidate models | `sns.barplot(...)` with `ax.bar_label(...)` | Clear ranking (`Soft Voting 0.9901` vs `LR 0.9429`) |
| Exact error breakdown (`TN, FP, FN, TP`) | `ConfusionMatrixDisplay.from_predictions(...)` | Whether errors are False Alarms (`FP`) or Missed Attacks (`FN`) |
| Classification threshold trade-off | `PrecisionRecallDisplay` / `RocCurveDisplay` | Optimal threshold under bank False-Negative cost constraints |

---

## 3. Scikit-Learn: Package Structure & Design Philosophy (Géron Ch. 2, pp. 72–73)

Scikit-Learn (`sklearn`) is the gold standard for classical ML API design—so clean that libraries across the entire ecosystem (`XGBoost`, `LightGBM`, `Optuna`, `PyTorch skorch`) imitate its exact conventions.

### Complete Scikit-Learn Submodule Map
| Submodule | Core Responsibility | Key Classes / Functions Used in Syllabus & Case Study 168 |
| :--- | :--- | :--- |
| **`sklearn.datasets`** | Toy data, fetchers & synthetic manifolds | `load_iris`, `fetch_openml`, `make_moons`, `make_blobs` |
| **`sklearn.model_selection`** | Splitting, CV & hyperparameter tuning | `train_test_split`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV` |
| **`sklearn.impute`** | Handling missing `NaN` values | `SimpleImputer`, `KNNImputer`, `IterativeImputer` |
| **`sklearn.preprocessing`** | Scaling, encoding & polynomial basis | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `OneHotEncoder`, `OrdinalEncoder`, `PolynomialFeatures` |
| **`sklearn.pipeline`** | Leakage-free sequential chaining | `Pipeline`, `make_pipeline` |
| **`sklearn.compose`** | Column-wise heterogeneous pipelines | `ColumnTransformer`, `make_column_transformer`, `make_column_selector` |
| **`sklearn.linear_model`** | Generalized linear models & SGD | `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, `SGDClassifier` |
| **`sklearn.neighbors`** | Instance-based nearest-neighbor models | `KNeighborsClassifier`, `KNeighborsRegressor` |
| **`sklearn.tree`** | CART decision trees | `DecisionTreeClassifier`, `DecisionTreeRegressor`, `plot_tree` |
| **`sklearn.svm`** | Support Vector Machines & kernels | `SVC`, `LinearSVC`, `SVR` |
| **`sklearn.naive_bayes`** | Generative probabilistic classifiers | `GaussianNB`, `MultinomialNB` |
| **`sklearn.ensemble`** | Voting, bagging, RF, boosting & stacking | **`VotingClassifier`**, `BaggingClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `StackingClassifier` |
| **`sklearn.cluster`** | Unsupervised clustering | `KMeans`, `DBSCAN`, `AgglomerativeClustering` |
| **`sklearn.decomposition`** | Dimensionality reduction | `PCA`, `IncrementalPCA`, `KernelPCA` |
| **`sklearn.neural_network`** | Shallow/medium tabular MLPs | `MLPClassifier`, `MLPRegressor` |
| **`sklearn.metrics`** | Evaluation scores & diagnostic displays | `f1_score`, `precision_score`, `recall_score`, `accuracy_score`, `confusion_matrix`, `classification_report`, `ConfusionMatrixDisplay`, `roc_auc_score`, `silhouette_score` |

---

### The 5 Scikit-Learn Design Principles (Géron Ch. 2, pp. 72–73)
1. **Consistency** (The 3 Duck-Typed Interfaces):
   - **Estimators** (`.fit(X[, y])`): Any object that learns statistics or weights from data (`StandardScaler`, `SimpleImputer`, `LogisticRegression`, `KMeans`, `VotingClassifier`).
   - **Transformers** (`.transform(X)` & `.fit_transform(X[, y])`): Estimators that convert datasets using learned parameters (`StandardScaler`, `OneHotEncoder`, `PCA`).
   - **Predictors** (`.predict(X)` & `.score(X, y)`): Estimators that make predictions given features (`LogisticRegression`, `DecisionTreeClassifier`, `VotingClassifier`). Classifiers also expose **`.predict_proba(X)`** (probability matrix of shape `(n_samples, n_classes)`) and/or **`.decision_function(X)`** (raw signed margin / log-odds).
2. **Inspection**:
   - **Hyperparameters** (passed to `__init__` by the human) are stored as public attributes with **no trailing underscore** (e.g., `dt.max_depth = 4`, `knn.n_neighbors = 7`).
   - **Learned parameters** (estimated during `.fit()`) **always end with a trailing underscore `_`** (e.g., `scaler.mean_`, `scaler.scale_`, `lr.coef_`, `lr.intercept_`, `lr.classes_`, `voting_clf.named_estimators_`, `lr.feature_names_in_`).
3. **Nonproliferation of Classes**:
   - Inputs and outputs are standard **NumPy arrays**, **SciPy sparse matrices**, or **Pandas DataFrames**—no proprietary dataset wrapper classes!
   - **Géron 2025 Modern Setting**: By default, transformers strip DataFrame column names and return NumPy arrays. Calling **`sklearn.set_config(transform_output="pandas")`** makes every transformer preserve DataFrame columns and indices automatically (*"Pandas in, Pandas out"*, Géron p. 73 footnote 11)! And **`sklearn.set_config(display="diagram")`** renders interactive HTML Pipeline diagrams inside Jupyter!
4. **Composition**:
   - Estimators compose recursively like Lego bricks: a `Pipeline` *is itself* an Estimator/Predictor; a `VotingClassifier` wraps `Pipeline`s inside its `estimators` list!
5. **Sensible Defaults**:
   - Every estimator works cleanly out of the box (`LogisticRegression()`, `RandomForestClassifier()`) before tuning any flags.

---

### Worked Numerical & Execution Trace: `Pipeline` + `Golden Rule` of `.transform()`
Look at Case Study 168's exact Logistic Regression pipeline:
```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42, max_iter=1000)
)
```
What happens internally when you run `lr_model.fit(X_train, y_train)` vs. `lr_model.predict_proba(X_test)`?
1. **During `.fit(X_train, y_train)`** (800 training URLs):
   - Step 1 calls `StandardScaler.fit_transform(X_train)`: computes `mean_ = [63.6062, 6.8050, 12.0150, 2326.5400]` and `scale_ = [27.0768, 6.4838, 4.7389, 2946.8962]` **strictly from the 800 training rows**, then outputs standardized `Z_train`.
   - Step 2 calls `LogisticRegression.fit(Z_train, y_train)`: fits `coef_ = [[-3.3623, 6.0078, 0.5101, -3.3395]]`, `intercept_ = [-0.5091]`.
2. **During `.predict_proba(X_test)`** (200 test URLs — or 1 live pasted URL in `app.py`!):
   - Step 1 calls **`StandardScaler.transform(X_test)`** (**NOT `fit_transform`!**): applies the *stored* training `mean_` and `scale_` to `X_test`!
   - Step 2 calls `LogisticRegression.predict_proba(Z_test)` using the learned `coef_` and `intercept_`.

> **The Golden Rule**: Call `.fit_transform()` **ONLY** on `X_train`. Call **ONLY `.transform()`** on `X_val`, `X_test`, or live production inputs! If you accidentally call `StandardScaler().fit_transform(X_single_row)` inside `app.py`, subtracting a 1-row mean from itself produces `0 / 0 = NaN`—crashing inference completely!

### Level 100 Composition: Custom Transformers (`BaseEstimator`, `TransformerMixin`) & `ColumnTransformer`
What if you want your saved `.joblib` model to accept **raw `(url, domain_age_days)`** directly and run Pandas/NumPy feature extraction *inside* the Scikit-Learn `Pipeline` itself (Géron Ch. 2, pp. 81–89)? Subclass `BaseEstimator` + `TransformerMixin`:
- **`BaseEstimator`** gives you free `.get_params()` and `.set_params()` (needed by `GridSearchCV`!) as long as `__init__` accepts explicit named args without `*args/**kwargs`.
- **`TransformerMixin`** gives you `.fit_transform()` for free once you write `.fit()` and `.transform()`!
- **`ColumnTransformer`** routes numerical columns to a scaling/imputing `Pipeline` and categorical columns to `OneHotEncoder` in parallel, recombining them cleanly (`sparse_threshold=0.3`).

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class UrlLexicalExtractor(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn transformer extracting Case Study 168 lexical counts from raw URLs."""
    def fit(self, X, y=None):
        return self  # stateless transformer: nothing to learn from data!

    def transform(self, X):
        urls = X["url"].astype(str)
        return pd.DataFrame({
            "url_length": urls.str.len(),
            "digit_count": urls.str.count(r"\d"),
            "special_char_count": urls.str.count(r"[^a-zA-Z0-9]"),
        }, index=X.index)

raw_preprocessor = ColumnTransformer([
    ("url_text", UrlLexicalExtractor(), ["url"]),
    ("age_num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["domain_age_days"]),
])

# Now raw (url, domain_age_days) feeds straight into an end-to-end Pipeline!
from sklearn.linear_model import LogisticRegression
end_to_end_clf = make_pipeline(raw_preprocessor, StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
```
Notice how `UrlLexicalExtractor` drops cleanly into `ColumnTransformer`—turning raw URL text + domain age directly into standardized predictions without duplicate manual feature-extraction scripts!

---

## 4. Complete Runnable End-to-End Script (Pandas + Matplotlib + Scikit-Learn)

This self-contained ~50-line script connects all three libraries on Case Study 168's dataset and reproduces the verified ensemble comparison:

```python
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import f1_score, classification_report, ConfusionMatrixDisplay

sklearn.set_config(transform_output="pandas")  # Pandas-in, Pandas-out (Géron 2025!)

# 1. Pandas: Load & verify Case Study 168 dataset
df = pd.read_csv("data/phishing_urls.csv")
FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X, y = df[FEATURE_COLS], df["is_phishing"]

# 2. Scikit-Learn: Stratified 80/20 split before any modeling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 3. Compose diverse models (scaling strictly inside Pipelines!)
lr_pipe  = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
dt_clf   = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

voting_clf = VotingClassifier(
    estimators=[("lr", lr_pipe), ("dt", dt_clf), ("knn", knn_pipe)],
    voting="soft",
)

# 4. Evaluate 5-fold CV (train) & Holdout Test F1
models = {"LogisticRegression": lr_pipe, "DecisionTree": dt_clf, "KNN(k=7)": knn_pipe, "SoftVoting": voting_clf}
for name, clf in models.items():
    cv_f1 = cross_val_score(clf, X_train, y_train, cv=5, scoring="f1").mean()
    clf.fit(X_train, y_train)
    test_f1 = f1_score(y_test, clf.predict(X_test))
    print(f"{name:18s} | 5-Fold CV F1: {cv_f1:.4f} | Test F1: {test_f1:.4f}")

print("\nSoft Voting Report:\n", classification_report(y_test, voting_clf.predict(X_test), digits=4))

# 5. Matplotlib OO side-by-side Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_estimator(lr_pipe, X_test, y_test, ax=axes[0], colorbar=False)
axes[0].set_title("Logistic Regression (11 FP, 1 FN)")
ConfusionMatrixDisplay.from_estimator(voting_clf, X_test, y_test, ax=axes[1], colorbar=False)
axes[1].set_title("Soft Voting Ensemble (2 FP, 0 FN)")
fig.tight_layout()
```

---

## 5. Common Pitfalls ("Wait, Why Did My Code Fail?")

### Pitfall 1: Pandas `.loc` vs. `.iloc` Inclusive/Exclusive Off-By-One Bug
```python
df.iloc[0:5]   # Returns 5 rows (positions 0, 1, 2, 3, 4)
df.loc[0:5]    # Returns 6 rows (labels 0, 1, 2, 3, 4, 5)!
```
Even worse: if your DataFrame was filtered or shuffled without `.reset_index(drop=True)`, `df.loc[0]` might throw `KeyError: 0` or return a totally different row than `df.iloc[0]`!

### Pitfall 2: Pandas 3.x `ChainedAssignmentError` (Copy-on-Write)
Writing `df[df["domain_age_days"] < 0]["domain_age_days"] = 0` fails in Pandas 3.x because `df[mask]` returns a read-only Copy-on-Write view! Always combine row and column selectors into one `.loc`: `df.loc[df["domain_age_days"] < 0, "domain_age_days"] = 0`.

### Pitfall 3: Scikit-Learn `UserWarning: X does not have valid feature names` in Production
When a model is `.fit()` on a Pandas `DataFrame`, Scikit-Learn records `clf.feature_names_in_`. If [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) passes a bare list `[[39, 0, 7, 4500]]` instead of a named `pd.DataFrame(..., columns=FEATURE_COLS)`, Scikit-Learn warns—and worse, if someone accidentally swaps two columns in a raw array, the model produces garbage silently! Always wrap live inputs in a `DataFrame` with `FEATURE_COLS`.

### Pitfall 4: Calling `.fit_transform()` Instead of `.transform()` on `X_test`
Running `scaler.fit_transform(X_test)` recomputes new mean/std from test samples—causing **Data Leakage** on batches and **total failure** (`std = 0 -> NaN`) on a single-URL query! Always call `.transform(X_test)` or keep preprocessing inside a `Pipeline`.

### Pitfall 5: Double-Underscore (`__`) Mistakes in `Pipeline` `GridSearchCV`
Suppose you build `make_pipeline(StandardScaler(), LogisticRegression())` and want to tune `C` inside `GridSearchCV`. Using `param_grid={"C": [0.1, 1, 10]}` crashes with `ValueError: Invalid parameter 'C' for estimator Pipeline`!
**Fix**: Use **double underscores `__`** following the step name (`make_pipeline` auto-lowercases class names):
- Single pipeline: `{"logisticregression__C": [0.1, 1.0, 10.0]}`
- Nested inside `VotingClassifier(estimators=[("lr", lr_pipe), ...])`: `{"lr__logisticregression__C": [0.1, 1.0, 10.0]}`!

---

## 6. External Examiner Viva Q&A Bank (10 Tough Questions)

**Q1. What is the difference between a Pandas `Series`, a `DataFrame`, and a NumPy `ndarray`?**  
*A:* A NumPy `ndarray` is a homogeneous $N$-dimensional C memory block indexed strictly by integer positions. A Pandas `Series` wraps a 1D array with an explicit labeled `Index`. A `DataFrame` is a 2D heterogeneous table of aligned `Series` sharing a common row `Index` and named columns.

**Q2. Compare `.loc` and `.iloc` in Pandas—including slice endpoint behavior.**  
*A:* `.loc` indexes by **row/column labels** and slices **inclusively** (`df.loc[0:4]` includes label `4`). `.iloc` indexes by **0-based integer positions** and slices **exclusively** on the right endpoint (`df.iloc[0:4]` returns positions `0, 1, 2, 3`), matching standard Python slicing.

**Q3. Why did Pandas 3.x enforce Copy-on-Write (CoW), and why does `df[mask]["col"] = val` fail?**  
*A:* Previously, chained indexing had ambiguous View-vs-Copy semantics (`SettingWithCopyWarning`), leading to subtle silent bugs. Under Copy-on-Write, every subset selection behaves logically as an independent copy until explicitly written via a single `.loc[mask, "col"] = val` call—preventing accidental mutation of parent DataFrames and raising `ChainedAssignmentError` immediately.

**Q4. Explain the difference between Matplotlib's `pyplot` state interface and its Object-Oriented (`Figure`/`Axes`) API.**  
*A:* `plt.plot(...)` relies on an implicit global state machine tracking the active figure/axes—convenient for one quick chart, but error-prone for complex multi-plot layouts. The OO API (`fig, axes = plt.subplots(...)`) returns explicit `Figure` (canvas) and `Axes` (individual subplot) objects, giving deterministic control over subplots, titles, legends, and layouts.

**Q5. Name and explain Scikit-Learn's 3 unified interfaces and 5 design principles from Géron Chapter 2.**  
*A:* The 3 interfaces are **Estimators** (`.fit`), **Transformers** (`.transform`, `.fit_transform`), and **Predictors** (`.predict`, `.score`, plus `.predict_proba`/`.decision_function`). The 5 design principles are **Consistency**, **Inspection** (public hyperparameters vs. `_`-suffixed learned attributes), **Nonproliferation of classes**, **Composition**, and **Sensible defaults**.

**Q6. What is the trailing underscore (`_`) convention in Scikit-Learn? Give 3 examples from Case Study 168.**  
*A:* Constructor hyperparameters have no trailing underscore (`max_depth`, `n_neighbors`), whereas attributes learned during `.fit()` always end with `_`: e.g., `scaler.mean_`, `lr.coef_`, `voting_clf.named_estimators_` (and `feature_names_in_`).

**Q7. Why must `.fit_transform()` NEVER be called on `X_test`, even if `X_test` has 10,000 rows?**  
*A:* Calling `.fit_transform(X_test)` learns new means/variances (or imputer medians / category vocabularies) from the test set instead of using the training set's learned mapping. That both **leaks test statistics** and **shifts the coordinate system** so test features no longer align with what the classifier's weights expect!

**Q8. Distinguish `.predict()`, `.predict_proba()`, and `.decision_function()` on a classifier.**  
*A:* `.predict(X)` returns discrete predicted class labels (`0` or `1`). `.predict_proba(X)` returns estimated class probabilities summing to `1.0` per row (required by Soft Voting!). `.decision_function(X)` returns raw unbounded signed scores/log-odds (e.g., $w^T z + b$ in Logistic Regression or margin distance in `SVC`)—useful for custom thresholding or ROC/PR curves when probabilities aren't computed.

**Q9. What does `sklearn.set_config(transform_output="pandas")` do, and why did Géron highlight it in the 2025 edition?**  
*A:* By default, Scikit-Learn transformers strip DataFrame column names and return NumPy arrays. Setting `transform_output="pandas"` configures all transformers to output Pandas DataFrames preserving original column names and row indices (*"Pandas in, Pandas out"*), making feature debugging and pipeline inspection effortless.

**Q10. How does `app.py` enforce a "schema contract" between training in `phishing_url_detection.ipynb` and live Streamlit serving?**  
*A:* `app.py` defines `FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]` matching the exact feature names and extraction formulas used during training (`extract_url_features`), packages them into a 1-row `pd.DataFrame`, and feeds them into the loaded `VotingClassifier`—which validates `feature_names_in_` and applies its embedded `StandardScaler`s via `.transform()` automatically without training-serving skew.
