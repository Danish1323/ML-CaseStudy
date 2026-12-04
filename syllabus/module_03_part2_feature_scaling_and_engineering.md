# Module III (Part 2): Feature Scaling, Transformations, Feature Engineering & Pipelines

> **Syllabus Alignment**: *Module III — Data Preprocessing & Feature Engineering: Feature scaling & transformations.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 2: End-to-End Machine Learning Project** (*Feature Scaling and Transformation*, *Custom Transformers*, *Transformation Pipelines*, pp. 77–90).  
> **Case Study Connection**: [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) & [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) — Case Study 168 (*Bank Email Phishing URL Detection*).

---

## 1. Why Feature Scaling Matters: Geometric & Computational Proof

In Case Study 168 ([data/phishing_urls.csv](file:///Users/danishshaikh1423/ML%20Case%20Study/data/phishing_urls.csv)), examine the raw scale ranges of our four features:
- `url_length`: **`17` to `124`** (std = `26.98`)
- `digit_count`: **`0` to `22`** (std = `6.47`)
- `special_char_count`: **`5` to `23`** (approx.)
- `domain_age_days`: **`1` to `9,489`** (std = `2,917.03`!)

### Geometric Proof: Why Unscaled KNN Fails in Case Study 168
Suppose we compare two URLs:
- **URL A** (Established bank): `digit_count = 0`, `domain_age_days = 4,500`
- **URL B** (Compromised old domain with heavy phishing digits): `digit_count = 20`, `domain_age_days = 4,505`
- **URL C** (Clean bank mirror registered slightly later): `digit_count = 0`, `domain_age_days = 4,530`

Without scaling, compute the squared Euclidean distance from A to B vs A to C:
$$d^2_{\text{raw}}(A, B) = (0 - 20)^2 + (4500 - 4505)^2 = 400 + 25 = \mathbf{425}$$
$$d^2_{\text{raw}}(A, C) = (0 - 0)^2 + (4500 - 4530)^2 = 0 + 900 = \mathbf{900}$$
A massive jump of **20 digits** (`digit_count` going from `0` to `max`!) contributes less than half as much distance as a meaningless **30-day WHOIS difference** (`4500` vs `4530`)! Effectively, unscaled KNN ignores `digit_count`, `special_char_count`, and `url_length` completely and turns into a 1-D nearest-neighbor lookup on `domain_age_days`.

Now divide by the standard deviations ($\sigma_{\text{digits}} \approx 6.47$, $\sigma_{\text{age}} \approx 2917$):
$$d^2_{\text{scaled}}(A, B) = \left(\frac{-20}{6.47}\right)^2 + \left(\frac{-5}{2917}\right)^2 \approx 9.555 + 0.000003 = \mathbf{9.555}$$
$$d^2_{\text{scaled}}(A, C) = 0 + \left(\frac{-30}{2917}\right)^2 \approx \mathbf{0.000106}$$
Immediately, A and C are recognized as near-twins while B is miles away!

### Optimization & Regularization Proof: Why Unscaled Linear Models & GD Struggle
1. **Elongated Cost Bowl (Condition Number $\kappa$)**: When feature $x_1$ is in $[0, 10]$ and $x_2$ is in $[0, 10{,}000]$, changing $\theta_2$ by `0.01` alters $\hat{y}$ by `100`, while changing $\theta_1$ by `0.01` alters $\hat{y}$ by `0.1`. The MSE contour surface stretches into a **razor-thin elongated ravine** (Géron Fig. 4-7, p. 145). Gradient Descent bounces sideways across the steep walls instead of walking toward the minimum!
2. **Unfair Regularization Penalty**: In `LogisticRegression(C=1.0)` (used in Case Study 168!) or `Ridge`, the $L_2$ penalty minimizes $\sum \theta_j^2$. Because `domain_age_days` is ~450× larger in magnitude than `digit_count`, `digit_count` needs a weight $\theta_{\text{digits}}$ roughly 450× larger to have equal predictive effect—so $L_2$ regularization crushes $\theta_{\text{digits}}$ unfairly while barely touching $\theta_{\text{age}}$!

### Master Algorithm Sensitivity Table (Memorize for Viva!)

| Algorithm | Needs Scaling? | Exact Mathematical Reason |
| :--- | :---: | :--- |
| **K-Nearest Neighbors (`KNN`)** | **YES** | Relies on Euclidean / Minkowski distances; large-scale features dominate. |
| **Logistic Regression** | **YES** | Uses gradient optimization (`lbfgs`) AND $L_2$ weight regularization (`C=1.0`). |
| **Linear / Ridge / Lasso / ElasticNet / SGD** | **YES** | GD convergence speed (condition number $\kappa$) and fair $L_1/L_2$ weight penalties require equal feature variance (note: unregularized SVD `LinearRegression` gives exact same predictions, though coefficients reflect units). |
| **Support Vector Machines (SVM / SVR)** | **YES** | Maximizes margin width in feature space and computes RBF kernel distances $\exp(-\gamma \lVert \mathbf{x}-\mathbf{x}'\rVert^2)$. |
| **PCA / K-Means / DBSCAN / GMM** | **YES** | PCA maximizes variance (unscaled `domain_age_days` captures 99.99% of raw variance!); K-Means & DBSCAN use Euclidean radii (`eps`). |
| **Neural Networks / MLPs / PyTorch** | **YES** | Smooth gradient flow across weights and prevents saturating sigmoid/tanh activations. |
| **Decision Trees (`CART`)** | **NO** | Single-feature threshold splits (`x_j <= t`) are **invariant to monotonic transformations**! |
| **Random Forests / Extra Trees** | **NO** | Ensembles of scale-invariant Decision Trees. |
| **Gradient Boosting / XGBoost / LightGBM** | **NO** | Built from scale-invariant regression trees. |
| **Naive Bayes (`CategoricalNB` / `GaussianNB`)** | **NO** | Models $P(x_j \mid y)$ independently per feature $j$ using that feature's own $\mu_j, \sigma_j$. |

---

## 2. Worked Hand-Calculations: `MinMaxScaler` vs. `StandardScaler` vs. `RobustScaler`

Let's take a tiny 5-element training array representing 4 normal observations and **1 extreme outlier** (e.g., a corrupted sensor or outlier `domain_age_days`):
$$\mathbf{x} = [10,\; 20,\; 30,\; 40,\; 1000]$$

Let's hand-calculate all three Scikit-Learn scalers step by step!

### A. Min-Max Scaling (Normalization) — `MinMaxScaler`
Squashes values linearly into `feature_range=(min, max)` (default $[0, 1]$; Géron p. 78 notes `(-1, 1)` is often preferred for neural networks):
$$x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

- Here $x_{\min} = 10$, $x_{\max} = 1000$, so range $= x_{\max} - x_{\min} = 1000 - 10 = \mathbf{990}$.
- Compute every entry:
  - $10 \to (10 - 10)/990 = \mathbf{0.0000}$
  - $20 \to (20 - 10)/990 = 10/990 \approx \mathbf{0.0101}$
  - $30 \to (30 - 10)/990 = 20/990 \approx \mathbf{0.0202}$
  - $40 \to (40 - 10)/990 = 30/990 \approx \mathbf{0.0303}$
  - $1000 \to (1000 - 10)/990 = 990/990 = \mathbf{1.0000}$
- **Look at the Outlier Catastrophe!** Four normal values spanning `[10, 40]` got **crushed into `[0.000, 0.030]`** (just 3% of the range!) because of a single `1000`!
- *Note on new test data*: If `X_test` contains `1500`, `MinMaxScaler` outputs `1.505` (outside `[0, 1]`) unless you set `clip=True` (Géron Ch. 2, p. 77).

### B. Standardization (Z-Score Scaling) — `StandardScaler`
Centers mean at $0$ and scales population standard deviation (`ddof=0` in Scikit-Learn!) to $1$:
$$z = \frac{x - \mu}{\sigma}, \qquad \mu = \frac{1}{m}\sum_{i=1}^m x_i, \qquad \sigma = \sqrt{\frac{1}{m}\sum_{i=1}^m (x_i - \mu)^2}$$

1. **Mean**: $\mu = \frac{10 + 20 + 30 + 40 + 1000}{5} = \frac{1100}{5} = \mathbf{220.0}$
2. **Squared Deviations**:
   - $(10 - 220)^2 = (-210)^2 = 44{,}100$
   - $(20 - 220)^2 = (-200)^2 = 40{,}000$
   - $(30 - 220)^2 = (-190)^2 = 36{,}100$
   - $(40 - 220)^2 = (-180)^2 = 32{,}400$
   - $(1000 - 220)^2 = (780)^2 = 608{,}400$
3. **Variance & Std**:
   $$\sigma^2 = \frac{44100 + 40000 + 36100 + 32400 + 608400}{5} = \frac{761{,}000}{5} = 152{,}200 \implies \sigma = \sqrt{152{,}200} \approx \mathbf{390.128}$$
4. **Z-Scores**:
   - $10 \to (10 - 220)/390.128 \approx \mathbf{-0.5383}$
   - $20 \to (20 - 220)/390.128 \approx \mathbf{-0.5127}$
   - $30 \to (30 - 220)/390.128 \approx \mathbf{-0.4870}$
   - $40 \to (40 - 220)/390.128 \approx \mathbf{-0.4614}$
   - $1000 \to (1000 - 220)/390.128 \approx \mathbf{+1.9993}$

- Notice: `StandardScaler` is **much less distorted** than `MinMaxScaler` (especially on larger samples), though extreme outliers still inflate $\mu$ and $\sigma$ somewhat.
- **Sparse Matrix Tip (Géron p. 78)**: Subtracting $\mu$ turns all zeros into $-\mu/\sigma$, destroying sparsity! For sparse matrices (like TF-IDF or One-Hot), use `StandardScaler(with_mean=False)` (or `MaxAbsScaler`).

### C. Robust Scaling — `RobustScaler`
Replaces mean/std with **Median ($Q_2$)** and **Interquartile Range ($\text{IQR} = Q_3 - Q_1$)**:
$$x_{\text{robust}} = \frac{x - \text{median}(x)}{Q_3 - Q_1}$$

1. On sorted `[10, 20, 30, 40, 1000]`:
   - $Q_1$ (25th percentile) = **`20.0`**
   - Median ($Q_2$, 50th percentile) = **`30.0`**
   - $Q_3$ (75th percentile) = **`40.0`**
   - $\text{IQR} = 40.0 - 20.0 = \mathbf{20.0}$
2. **Scaled Values**:
   - $10 \to (10 - 30)/20 = \mathbf{-1.0}$
   - $20 \to (20 - 30)/20 = \mathbf{-0.5}$
   - $30 \to (30 - 30)/20 = \mathbf{0.0}$
   - $40 \to (40 - 30)/20 = \mathbf{+0.5}$
   - $1000 \to (1000 - 30)/20 = \mathbf{+48.5}$

### Side-by-Side Comparison

| Input $x$ | `MinMaxScaler` | `StandardScaler` | `RobustScaler` |
| :---: | :---: | :---: | :---: |
| `10` | `0.0000` | `-0.5383` | **`-1.0`** |
| `20` | `0.0101` | `-0.5127` | **`-0.5`** |
| `30` | `0.0202` | `-0.4870` | **`0.0`** |
| `40` | `0.0303` | `-0.4614` | **`+0.5`** |
| `1000` (Outlier!) | `1.0000` | `+1.9993` | **`+48.5`** |

**Rule of Thumb**:
- Use **`StandardScaler`** as your **default** (this is what Case Study 168 uses inside `lr_model` and `knn_model`!).
- Use **`MinMaxScaler`** when bounded inputs are strictly needed (e.g., image pixels `0–255 -> [0, 1]` or sigmoid/neural inputs).
- Use **`RobustScaler`** when your numeric columns contain **severe outliers** you must preserve without squashing normal rows (e.g., network traffic spikes, fraudulent transaction amounts). *(Reminder: Note that `RobustScaler` leaves the outlier at `+48.5`—if extreme values hurt linear models, combine with clipping or a log/power transform first!)*

---

## 3. Transforming Heavy-Tailed & Skewed Features (Géron Ch. 2, pp. 78–81)

Scaling linearly ($ax + b$) **cannot fix skewness**! Look at `domain_age_days` in Case Study 168 or `population` in California Housing:
- In Case Study 168, phishing URLs pack tightly between `1` and `220` days, while legitimate banks stretch all the way out to `9,489` days (a long right tail!).
- If you apply `StandardScaler` directly, almost all phishing sites (`1–220`) get squashed into `[-0.78, -0.70]`, leaving little room for linear separation.

### 1. Log & Square-Root Compression
For positive, heavy right-tailed distributions (power-law or exponential tails):
- **Log Transform**: Replace $x$ with $\ln(x)$, or **`np.log1p(x)`** $= \ln(1 + x)$ when zeros exist (since $\ln(0) = -\infty$!).
  - Watch the compression: `1 -> 0.69`, `10 -> 2.40`, `100 -> 4.62`, `1,000 -> 6.91`, `10,000 -> 9.21`.
  - Equal multiplicative ratios (`10x`) become equal additive steps (`+2.30`)!
- **Square Root Transform ($\sqrt{x}$)**: Gentler compression for moderate right-skew (e.g., Poisson count features like `digit_count`).

### 2. Box-Cox & Yeo-Johnson Power Transforms (`PowerTransformer`)
Instead of guessing between $\sqrt{x}$, $x^{0.3}$, or $\ln(x)$, `PowerTransformer` uses Maximum Likelihood Estimation (MLE) to find the optimal exponent $\lambda$ that makes the transformed data **as Gaussian (normal) as possible**:

1. **Box-Cox Transform** (strictly requires $x > 0$!):
   $$x^{(\lambda)}_{\text{BC}} = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0 \\ \ln(x) & \text{if } \lambda = 0 \end{cases}$$
2. **Yeo-Johnson Transform** (default in Scikit-Learn; works smoothly for **zero and negative values** too!):
   $$x^{(\lambda)}_{\text{YJ}} = \begin{cases} \dfrac{(x + 1)^\lambda - 1}{\lambda} & \text{if } \lambda \neq 0,\; x \ge 0 \\[6pt] \ln(x + 1) & \text{if } \lambda = 0,\; x \ge 0 \\[6pt] -\dfrac{(-x + 1)^{2-\lambda} - 1}{2 - \lambda} & \text{if } \lambda \neq 2,\; x < 0 \\[6pt] -\ln(-x + 1) & \text{if } \lambda = 2,\; x < 0 \end{cases}$$

```python
from sklearn.preprocessing import PowerTransformer

# Automatically fits optimal lambda AND standardizes (mean=0, std=1) by default!
pt = PowerTransformer(method="yeo-johnson", standardize=True)
X_gaussian = pt.fit_transform(X_train[["domain_age_days", "digit_count"]])
print("Learned lambdas:", pt.lambdas_)
```
On skewed domain ages `[10, 50, 200, 1000, 5000, 9000]`, `PowerTransformer` automatically learns $\lambda \approx 0.045$ (very close to $\lambda=0$, i.e. $\ln(x)$!), converting the skewed tail into an almost symmetric bell curve!

### 3. Bucketizing / Quantile Discretization (`KBinsDiscretizer`, `QuantileTransformer`)
Chops a continuous variable into $B$ buckets (`strategy="quantile"` gives equal-populated bins so the output is nearly uniform; `strategy="uniform"` gives equal-width intervals).
- `QuantileTransformer(output_distribution="normal")` maps ranks via inverse Gaussian CDF into a clean normal distribution (though it erases relative outlier distances!).

### 4. Transforming the Target Variable (`TransformedTargetRegressor` — Géron pp. 80–81)
What if the **target $y$** (e.g., `median_house_value` or insurance claim payout) has a heavy right tail? If you train on $\ln(y)$, `model.predict()` returns $\ln(\hat{y})$ instead of dollars! Calling `np.exp()` manually is error-prone. Scikit-Learn's **`TransformedTargetRegressor`** handles both forward transformation during `.fit()` and automatic `.inverse_transform()` during `.predict()`:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
import numpy as np

model = TransformedTargetRegressor(
    regressor=Ridge(),
    func=np.log1p,
    inverse_func=np.expm1,  # Automatically converts predictions back to original units!
)
```

---

## 4. Multimodal Features & Gaussian RBF Similarity (Géron Ch. 2, pp. 79–85)

Monotonic transforms like $\ln(x)$ or Box-Cox **cannot fix multimodal distributions** (distributions with 2+ distinct peaks).
- *Géron Ch. 2 Example*: California `housing_median_age` has sharp spikes around 16 and 35 years.
- *Case Study 168 Example*: `domain_age_days` is strongly **bimodal**—phishing URLs cluster around `100` days while legitimate bank URLs cluster around `4,200` days!

### Method A: Bucketize + One-Hot Encode
Turn continuous ranges (`0–180`, `180–500`, `500–2000`, `2000+` days) into categorical buckets via `KBinsDiscretizer(encode="onehot")` so a linear model can assign an independent weight to each age regime!

### Method B: Gaussian Radial Basis Function (RBF) Similarity Features
Create a smooth continuous feature measuring how close input $x$ is to a specific peak (mode) $c$:
$$\phi_{\gamma}(x, c) = \exp\!\big(-\gamma (x - c)^2\big)$$
- When $x = c$: distance $= 0 \implies \exp(0) = \mathbf{1.0}$ (maximum similarity!).
- As $x$ moves away from $c$: similarity decays exponentially toward **`0.0`**.
- **Hyperparameter $\gamma$ (gamma)**: Controls bell width. Small $\gamma$ = wide, gentle similarity bell; large $\gamma$ = narrow, razor-sharp spike around $c$.

**Hand-Worked Calculation (`c = 100` days, $\gamma = 0.001$)**:
- URL at `110` days: $\exp(-0.001 \times (110 - 100)^2) = \exp(-0.1) \approx \mathbf{0.9048}$ (very close to peak!)
- URL at `12` days: $\exp(-0.001 \times (12 - 100)^2) = \exp(-7.744) \approx \mathbf{0.00043}$
- URL at `4200` days: $\exp(-0.001 \times 4100^2) \approx \mathbf{0.0000}$

In Scikit-Learn (Géron Ch. 2, p. 80 & p. 84):
```python
from sklearn.metrics.pairwise import rbf_kernel

age_simil_100 = rbf_kernel(df[["domain_age_days"]], [[100]], gamma=0.001)
```

For multi-dimensional peaks (like geographic `latitude` & `longitude` clusters in California Housing, or 2D feature hotspots), Géron builds a **`ClusterSimilarity` custom transformer** (shown in Section 6 below) that runs `KMeans` inside `.fit()` to discover the $K$ cluster centroids automatically and calls `rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)` inside `.transform()`!

---

## 5. Domain-Driven Feature Engineering & Cyclical Time Encoding

> *"Coming up with features is difficult, time-consuming, requires expert knowledge. Applied machine learning is basically feature engineering."* — Andrew Ng

### 1. Ratio & Domain-Specific Interaction Features
Linear models ($\theta_0 + \theta_1 x_1 + \theta_2 x_2$) **cannot multiply or divide features on their own**! Creating meaningful ratios unlocks linear separability:
- **California Housing (Géron Ch. 2, p. 68 & p. 89)**:
  - `rooms_per_household = total_rooms / households`
  - `bedrooms_ratio = total_bedrooms / total_rooms`
  - `people_per_house = population / households`
- **Case Study 168 (Phishing URL Engineering)**:
  In [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py), raw URL strings yield `url_length`, `digit_count`, and `special_char_count`. In production upgrades, security engineers add:
  - **Density ratios**: `digits_per_length = digit_count / url_length`, `special_char_ratio = special_char_count / url_length`. *(Note: A long legitimate marketing URL with tracking parameters might have `url_length = 110` and `digit_count = 10` $\to$ ratio `0.09`, whereas a raw IP phishing URL has `digit_count = 20 / 66 = 0.30`!)*
  - **Structural flags**: `has_https` (`0/1`), `has_ip_address` (regex for IPv4), `has_at_symbol` (`@` redirects browsers to everything *after* `@`!), `subdomain_count` (catches `sbi.com.kyc-confirm-419.top`).
  - **Shannon Character Entropy**: $H(\text{url}) = -\sum_c p_c \log_2 p_c$ — catches randomly generated Domain Generation Algorithm (DGA) strings (`xj9k2m8q.xyz`) which exhibit high character entropy compared to natural English brand names!

### 2. Cyclical Time Features (`sin` / `cos` Unit-Circle Encoding!)
Suppose a bank logs `email_hour` $\in \{0, 1, 2, \dots, 23\}$ (phishing campaigns often blast in off-hours).
- **The Trap with Raw Hours**: Numerically, `|23 - 0| = 23` (maximum distance!) even though `23:00` and `00:00` are **1 hour apart**, just as close as `00:00` and `01:00`!
- **The Solution (Project onto a 2D Unit Circle of Period $P = 24$)**:
  $$x_{\sin} = \sin\!\left(\frac{2\pi \cdot t}{P}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi \cdot t}{P}\right)$$
  *(Works identically for `day_of_week` with $P=7$, `day_of_year` with $P=365.25$, or compass angle with $P=360^\circ$!)*

**Verify the Geometry by Hand**:
- `t = 23` ($23:00$): $\sin(2\pi \cdot 23/24) = \mathbf{-0.2588}$, $\cos(2\pi \cdot 23/24) = \mathbf{+0.9659}$
- `t = 0` ($00:00$): $\sin(0) = \mathbf{0.0000}$, $\cos(0) = \mathbf{+1.0000}$
- `t = 1` ($01:00$): $\sin(2\pi \cdot 1/24) = \mathbf{+0.2588}$, $\cos(2\pi \cdot 1/24) = \mathbf{+0.9659}$
- `t = 12` ($12:00$): $\sin(\pi) = \mathbf{0.0000}$, $\cos(\pi) = \mathbf{-1.0000}$

Check the Euclidean distance:
$$d(23:00, 00:00) = \sqrt{(-0.2588 - 0)^2 + (0.9659 - 1)^2} \approx \mathbf{0.261} = d(00:00, 01:00)!$$
Meanwhile, `12:00` sits at $(0, -1)$ on the exact opposite side of the clock ($d = 2.0$)! And notice why you need **BOTH** `sin` and `cos`: using only `sin` makes `02:00` and `10:00` produce the **exact same `sin` value** (`0.500`)! Only the `(sin, cos)` pair uniquely identifies every point on the clock!

### 3. Text & Substring Features (`CountVectorizer` / `TfidfVectorizer`)
To extract character patterns directly from raw URL strings (like `.xyz`, `verify`, `cmd=_login`) without manual regex lists:
`TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=2000)` turns any URL into a weighted character 3-to-5-gram sparse vector.

---

## 6. Custom Scikit-Learn Transformers (Géron Ch. 2, pp. 81–85)

### Case A: Stateless Transformers — `FunctionTransformer`
When a transformation needs **zero learned parameters** during `fit()` (e.g., $\log(1+x)$, ratios, cyclical sin/cos):

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer

# 1. Log1p transformer with explicit inverse (for TransformedTargetRegressor or debugging)
log1p_tr = FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one")

# 2. Ratio transformer computing col0 / col1
def compute_ratio(X):
    return X[:, [0]] / np.maximum(X[:, [1]], 1)  # Safe guard against zero division!

def ratio_names(transformer, feature_names_in):
    return [f"{feature_names_in[0]}_per_{feature_names_in[1]}"]

ratio_tr = FunctionTransformer(compute_ratio, feature_names_out=ratio_names)
```

### Case B: Trainable Custom Transformers (`BaseEstimator, TransformerMixin`)
When your transformer **must learn parameters from `X_train` during `.fit()`** (e.g., cluster centers, quantiles, percentile caps), write a class inheriting from:
1. **`TransformerMixin`**: Automatically gives you `.fit_transform(X, y)` by calling `.fit(X, y).transform(X)`.
2. **`BaseEstimator`**: Automatically gives you `.get_params()` and `.set_params()` so `GridSearchCV` and `clone()` can tune your custom hyperparameters!
   - **Strict Constructor Rule (Géron p. 83)**: Do **NOT** use `*args` or `**kwargs` in `__init__`, and assign every constructor parameter directly to an identically named attribute (`self.gamma = gamma`) without modifying it!

Let's inspect **two complete custom transformers**: Géron's `ClusterSimilarity` (p. 84) AND a practical Case Study 168 `QuantileClipper`:

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.utils.validation import check_array, check_is_fitted

# Example 1: Géron Ch. 2 ClusterSimilarity (p. 84)
class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y=None, sample_weight=None):
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
        self.kmeans_.fit(X, sample_weight=sample_weight)
        self.n_features_in_ = X.shape[1]
        return self  # MUST always return self!

    def transform(self, X):
        check_is_fitted(self)  # Verifies trailing-underscore attributes exist!
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

    def get_feature_names_out(self, names=None):
        return [f"Cluster {i} similarity" for i in range(self.n_clusters)]


# Example 2: Percentile Winsorizer / Clipper (learns caps ONLY from X_train!)
class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X_arr = check_array(X)
        self.lower_bounds_ = np.quantile(X_arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.quantile(X_arr, self.upper_q, axis=0)
        self.n_features_in_ = X_arr.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        X_arr = check_array(X)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return input_features if input_features is not None else [
            f"x{i}" for i in range(self.n_features_in_)
        ]
```
*(Bonus tip from Géron p. 84: Verify any custom class against Scikit-Learn's official contract using `from sklearn.utils.estimator_checks import check_estimator; check_estimator(QuantileClipper())`!)*

---

## 7. Mastering `Pipeline` and `ColumnTransformer` (Leakage-Free Architecture)

In real ML systems, different columns need completely different transformation chains, and all steps must be stitched together cleanly without leaking a single byte of validation/test statistics.

### Full Géron-Style Production `ColumnTransformer` + `Pipeline`
Let's wire together an end-to-end preprocessing + modeling pipeline for an enriched Case Study 168 URL table (`url_length`, `digit_count`, `special_char_count`, `domain_age_days`, `email_hour`, `tld`):

```python
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

# Optional: interactive HTML diagram in Jupyter!
sklearn.set_config(display="diagram")

def digit_ratio(X):
    return X[:, [0]] / np.maximum(X[:, [1]], 1)

def encode_cyclical_hour(X):
    radians = 2 * np.pi * X / 24.0
    return np.hstack([np.sin(radians), np.cos(radians)])

ratio_pipe = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(digit_ratio, feature_names_out=lambda t, n: ["digits_per_len"]),
    StandardScaler(),
)

log_age_pipe = make_pipeline(
    SimpleImputer(strategy="median", add_indicator=True),  # Preserves hidden WHOIS signal!
    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
    StandardScaler(),
)

cyclical_time_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    FunctionTransformer(encode_cyclical_hour, feature_names_out=lambda t, n: ["hour_sin", "hour_cos"]),
)

cat_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)

default_num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

preprocessing = ColumnTransformer([
    ("digit_ratio", ratio_pipe, ["digit_count", "url_length"]),
    ("age_log", log_age_pipe, ["domain_age_days"]),
    ("hour_cyc", cyclical_time_pipe, ["email_hour"]),
    ("cat", cat_pipe, make_column_selector(dtype_include=object)),
], remainder=default_num_pipe)  # Remaining numeric cols (url_length, special_char_count) get default_num_pipe!

full_model = Pipeline([
    ("prep", preprocessing),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
```

### 4 Architectural Rules Examiners Check (Géron pp. 86–90)
1. **Pipeline Intermediate Steps Must Be Transformers**: Every step except the final one must implement `.fit_transform()`. Only the final step may be a predictor (`.predict()`, `.predict_proba()`).
2. **`ColumnTransformer` Remainder Behavior**: Columns *not* listed in any `(name, transformer, cols)` triplet are **dropped by default** (`remainder="drop"`). Pass `remainder="passthrough"` or a `default_num_pipe` to retain them!
3. **Sparse Threshold (`sparse_threshold=0.3`)**: When mixing dense outputs (`StandardScaler`) and sparse outputs (`OneHotEncoder`), `ColumnTransformer` computes overall matrix density; if density $< 0.3$ it returns a sparse matrix, otherwise dense.
4. **Hyperparameter Grid Search Syntax (Double Underscore `__`)**: In `GridSearchCV(full_model, param_grid)`, address nested hyperparameters with `__`, e.g., `"prep__age_log__simpleimputer__strategy": ["median", "mean"]` or `"clf__C": [0.1, 1.0, 10.0]`! (That's why step names cannot contain `__`!)

### Connecting Back to Case Study 168 (`phishing_url_detection.ipynb` & `app.py`)
In Case Study 168:
- `lr_model = make_pipeline(StandardScaler(), LogisticRegression(...))`
- `knn_model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))`
- `dt_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5)` *(deliberately unscaled!)*
All three sit inside `VotingClassifier(..., voting="soft")`, saved as a single artifact [models/phishing_voting_ensemble.joblib](file:///Users/danishshaikh1423/ML%20Case%20Study/models/phishing_voting_ensemble.joblib). Thus [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) simply passes raw integer features (`url_length=71, digit_count=9, special_char_count=15, domain_age_days=12`) directly to `model.predict_proba(features_df)`—zero manual scaling code, zero risk of training-serving skew!

---

## 8. High-Probability Viva Questions & Model Answers (10 Questions)

1. **Why do KNN and Logistic Regression in Case Study 168 require `StandardScaler`, while `DecisionTreeClassifier` does not?**
   - *Answer*: `domain_age_days` (`1–9,489`) is orders of magnitude larger than `digit_count` (`0–22`). Without scaling, Euclidean distance in KNN is 99.9% dictated by domain age, and Logistic Regression's gradient optimization & $L_2$ regularization (`C=1.0`) penalize weights unevenly. Decision Trees evaluate single-feature thresholds (`x <= t`), which are invariant to monotonic rescaling.
2. **Compare `MinMaxScaler`, `StandardScaler`, and `RobustScaler` on a dataset with a single extreme outlier.**
   - *Answer*: `MinMaxScaler` divides by $x_{\max} - x_{\min}$, crushing all normal points into a tiny sub-interval near `0`. `StandardScaler` centers on $\mu$ and scales by $\sigma$, resisting outliers much better though $\mu, \sigma$ still shift slightly. `RobustScaler` uses Median and $\text{IQR} = Q_3 - Q_1$, completely ignoring the extreme tails when computing scaling statistics.
3. **Why does Scikit-Learn warn against calling `StandardScaler().fit_transform(X)` before `train_test_split`?**
   - *Answer*: Computing $\mu$ and $\sigma$ on the full dataset leaks test-set mean and variance information into training (**Data Leakage**), causing overly optimistic evaluation scores. Always fit inside `X_train` or inside a `Pipeline`.
4. **How do you scale a SciPy sparse matrix without blowing up RAM?**
   - *Answer*: Use `StandardScaler(with_mean=False)` (or `MaxAbsScaler`), because subtracting a nonzero mean turns every `0` entry into $-\mu/\sigma$, converting the sparse matrix into a giant dense matrix.
5. **What is the difference between Box-Cox and Yeo-Johnson power transformations?**
   - *Answer*: Both estimate an optimal exponent $\lambda$ via MLE to make skewed distributions Gaussian-like, but **Box-Cox requires strictly positive values ($x > 0$)**, whereas **Yeo-Johnson supports zeros and negative numbers** smoothly.
6. **When would you add Gaussian RBF similarity features instead of a log transform?**
   - *Answer*: A log transform compresses a single heavy right tail, whereas **Gaussian RBF features** ($\exp(-\gamma(x - c)^2)$) handle **multimodal** distributions (or 2D spatial clusters via `ClusterSimilarity`) by measuring proximity to each mode $c$ separately.
7. **Why do cyclical features like `hour_of_day` need BOTH `sin` and `cos` encodings?**
   - *Answer*: Raw hours `23` and `0` appear numerically far apart (`23` units). Mapping to the unit circle via $\sin(2\pi t / 24)$ and $\cos(2\pi t / 24)$ makes `23:00` and `00:00` equidistant from `00:00` and `01:00`. Using only `sin` creates ambiguity (e.g., `02:00` and `10:00` share the same sine), so both coordinates are required to uniquely specify the angle.
8. **Why must custom transformers inherit from `BaseEstimator` and `TransformerMixin` and avoid `*args/**kwargs` in `__init__`?**
   - *Answer*: `TransformerMixin` provides `fit_transform()` automatically, while `BaseEstimator` provides `get_params()` and `set_params()` (needed by `GridSearchCV` and `clone()`), which inspect `__init__` parameter signatures directly and break if `*args` or `**kwargs` are used.
9. **What is `TransformedTargetRegressor` and when is it useful?**
   - *Answer*: When the regression target $y$ is skewed (e.g., house prices or claim sizes), `TransformedTargetRegressor` automatically transforms $y$ (e.g., via `np.log1p` or `StandardScaler`) before training and calls `inverse_transform` (`np.expm1`) on predictions, preventing unit-mismatch bugs.
10. **How do you tune a hyperparameter inside a nested `ColumnTransformer` step using `GridSearchCV`?**
    - *Answer*: Join step names using double underscores (`__`), e.g., `"prep__geo__n_clusters": [5, 10, 15]` (Géron Ch. 2, p. 95).
