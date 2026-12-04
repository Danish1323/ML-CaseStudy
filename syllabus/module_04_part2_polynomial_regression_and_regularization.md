# Module IV (Part 2): Polynomial Regression, Bias-Variance Tradeoff, Learning Curves & Regularization

> **Syllabus Alignment**: *Module IV — Supervised Learning: Regression (Polynomial Regression, Overfitting/Underfitting, Bias-Variance, Regularization).*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 4: Training Models** (*Polynomial Regression*, *Learning Curves*, *The Bias/Variance Trade-Off*, *Regularized Linear Models*, pp. 153–167).  
> **Case Study Connection**: [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) & [04_external_examiner_viva_defense.md](file:///Users/danishshaikh1423/ML%20Case%20Study/docs/04_external_examiner_viva_defense.md) — Case Study 168 (*Why `LogisticRegression` applies $L_2$ regularization `C=1.0`, why `DecisionTree` caps `max_depth=4, min_samples_leaf=5` to tame variance, and why correlated lexical features behave differently under $L_1$ vs $L_2$*).

---

## 1. Polynomial Regression: Fitting Curves With a "Linear" Model

What if the true relationship between $x$ and $y$ is curved—like a noisy parabola $y = 0.5x^2 + x + 2 + \epsilon$ (Géron p. 153)? A straight line $\theta_0 + \theta_1 x$ fails systematically across the entire domain.

### The Basis-Expansion Trick
You do not need a brand-new optimizer—just **append powers and cross-products of existing features as new columns**, then train ordinary **Linear Regression** in that expanded feature space!
$$\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 (x_1^2) = \theta_0 + \theta_1 z_1 + \theta_2 z_2$$
- **Non-linear in raw feature $x_1$** (the curve bends smoothly in $(x_1, y)$ space!).
- **Strictly linear in parameters $\boldsymbol{\theta}$** (MSE stays a convex quadratic bowl, solved identically by SVD or Gradient Descent!).

### Interaction Terms & Combinatorial Feature Explosion Math
With $n \ge 2$ features, `PolynomialFeatures(degree=d)` adds **every power AND every interaction term** up to total degree $d$. For two features $(a, b)$ and `degree=3` (`include_bias=False`):
$$[a, b] \;\longrightarrow\; \underbrace{a,\; b}_{\text{deg } 1},\quad \underbrace{a^2,\; ab,\; b^2}_{\text{deg } 2},\quad \underbrace{a^3,\; a^2b,\; ab^2,\; b^3}_{\text{deg } 3} \qquad (9\text{ features, plus bias } 1 = 10)$$

Why does feature count explode so dramatically? By the **Stars-and-Bars combinatorial identity**, counting monomials $x_1^{e_1} x_2^{e_2}\cdots x_n^{e_n}$ with $e_1 + \dots + e_n \le d$ equals choosing $d$ objects with repetition from $\{1, x_1, \dots, x_n\}$:
$$N_{\text{features}}(n, d) = \binom{n + d}{d} = \frac{(n + d)!}{d!\, n!} \qquad \big(\text{or } \tbinom{n+d}{d} - 1 \text{ when } \texttt{include\_bias=False}\big)$$

| Original Features $n$ | `degree=2` | `degree=3` | `degree=5` | Engineering Impact |
| :---: | :---: | :---: | :---: | :--- |
| **$n = 4$** *(Case Study 168)* | `15` | `35` | `126` | Manageable with Ridge/Lasso regularization |
| **$n = 10$** | `66` | `286` | `3,003` | Needs strong regularization |
| **$n = 20$** | `231` | `1,771` | `53,130` | Severe overfitting & speed bottleneck |
| **$n = 100$** | `5,151` | **`176,851`** | **`96,560,646`** | **Instant RAM / CPU crash!** |

### Two Mandatory Pipeline Rules for Polynomial Regression
1. **Set `include_bias=False`** before `LinearRegression`, `Ridge`, `Lasso`, or `StandardScaler`—because linear estimators fit `intercept_` separately, and scaling a constant `1` column is pointless/redundant.
2. **Always apply `StandardScaler()` AFTER `PolynomialFeatures`!** If $x \in [0, 100]$, then $x^{10} = 10^{20}$ while $x^1 = 10^2$—an 18-order-of-magnitude gap that destroys Gradient Descent and regularization!

```python
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

poly_pipe = make_pipeline(
    PolynomialFeatures(degree=3, include_bias=False),
    StandardScaler(),       # Scale polynomial terms AFTER expansion!
    Ridge(alpha=1.0),
)
```

---

## 2. The Bias-Variance Decomposition: Exact Formula & Bullseye Analogy

Train a Degree-1 line on quadratic data and it **underfits**. Train a Degree-300 polynomial (Géron Fig. 4-14, p. 155) and it wiggles wildly through every training point—**overfitting** horribly. **Why?**

### Exact Mathematical Decomposition
Suppose true targets obey $y = f(\mathbf{x}) + \epsilon$, where $\mathbb{E}[\epsilon] = 0$ and $\text{Var}(\epsilon) = \sigma_\epsilon^2$ (irreducible noise). Over many randomly sampled training sets $\mathcal{D}$, our model produces predictions $\hat{f}(\mathbf{x}_0)$ at a fixed test input $\mathbf{x}_0$, with average prediction $\bar{f}(\mathbf{x}_0) = \mathbb{E}_{\mathcal{D}}[\hat{f}(\mathbf{x}_0)]$.

Expand the expected squared prediction error at $\mathbf{x}_0$:
$$\begin{aligned}
\mathbb{E}\!\left[\big(y - \hat{f}(\mathbf{x}_0)\big)^2\right]
&= \mathbb{E}\!\left[\big(f(\mathbf{x}_0) + \epsilon - \bar{f}(\mathbf{x}_0) + \bar{f}(\mathbf{x}_0) - \hat{f}(\mathbf{x}_0)\big)^2\right] \\
&= \underbrace{\big(f(\mathbf{x}_0) - \mathbb{E}[\hat{f}(\mathbf{x}_0)]\big)^2}_{\textbf{Bias}^2}
 + \underbrace{\mathbb{E}\!\left[\big(\hat{f}(\mathbf{x}_0) - \mathbb{E}[\hat{f}(\mathbf{x}_0)]\big)^2\right]}_{\textbf{Variance}}
 + \underbrace{\sigma_\epsilon^2}_{\textbf{Irreducible Error}}
\end{aligned}$$
*(Cross terms vanish because $\mathbb{E}[\epsilon] = 0$, noise $\epsilon$ is independent of $\hat{f}$, and $\mathbb{E}[\bar{f} - \hat{f}] = 0$!)*

### Visualizing All 4 Regimes: The Archer Bullseye Diagram

```text
          LOW VARIANCE (Tightly Clustered)      HIGH VARIANCE (Wildly Scattered)
        ┌───────────────────────────────────┬───────────────────────────────────┐
   LOW  │          IDEAL SWEET SPOT         │       OVERFITTING (Complex)       │
  BIAS  │           . .                     │        .    *     .               │
        │          . (◎) .                  │      *     (◎)  .     *           │
        │           . .                     │         .      *   .              │
        │  Accurate on avg & consistent!    │  Right on avg, erratic per shot!  │
        ├───────────────────────────────────┼───────────────────────────────────┤
  HIGH  │       UNDERFITTING (Simple)       │         WORST-CASE MODEL          │
  BIAS  │   . .                             │    *       .                      │
        │  . .      (◎)                     │      .         (◎)                │
        │   .                               │    .    *                         │
        │  Consistently misses bullseye!    │  Consistently wrong AND erratic!  │
        └───────────────────────────────────┴───────────────────────────────────┘
```

1. **$\text{Bias}^2$ (Error from Oversimplified Assumptions)**:
   - Measures how far the model's *expected* prediction lands from true $f(\mathbf{x}_0)$.
   - *High Bias $\implies$ Underfitting*: e.g., fitting a straight line to curved data, or `DecisionTreeClassifier(max_depth=1)`.
   - *(Géron Footnote 6, p. 158: Do NOT confuse statistical **Bias** with the linear model **bias/intercept parameter $\theta_0$**!)*
2. **$\text{Variance}$ (Sensitivity to Training Sample Fluctuations)**:
   - Measures how wildly $\hat{f}(\mathbf{x}_0)$ swings if you perturb `X_train`.
   - *High Variance $\implies$ Overfitting*: e.g., Degree-300 polynomial or unconstrained `DecisionTree(max_depth=None, min_samples_leaf=1)`.
3. **Irreducible Error ($\sigma_\epsilon^2$)**:
   - Inherent randomness/unobserved factors (e.g., two identical-length URLs where one sits on a hacked university blog and one doesn't). **No ML algorithm can eliminate $\sigma_\epsilon^2$**—only cleaner data or new signal (live blocklists!) shrinks it.

> **Case Study 168 Connection**: Look at our ensemble in [04_external_examiner_viva_defense.md](file:///Users/danishshaikh1423/ML%20Case%20Study/docs/04_external_examiner_viva_defense.md):
> - `LogisticRegression` has higher bias (`0.9429` Test F1) and tiny variance.
> - An unconstrained `DecisionTree` has tiny bias and dangerous variance! Capping `max_depth=4, min_samples_leaf=5` trades a pinch of bias for a huge drop in variance (`0.9852` Test F1), and Soft Voting across three diverse models drops variance further (`0.9901` Test F1)!

---

## 3. Reading & Diagnosing Learning Curves Step-by-Step (Géron pp. 154–158)

A **Learning Curve** plots **Training RMSE** and **Validation RMSE** as a function of training subset size $m = 1, 2, \dots, N$ (or training iterations when `exploit_incremental_learning=True`):

```python
import numpy as np
from sklearn.model_selection import learning_curve
from sklearn.linear_model import LinearRegression

train_sizes, train_scores, valid_scores = learning_curve(
    LinearRegression(), X, y,
    train_sizes=np.linspace(0.01, 1.0, 40),
    cv=5,
    scoring="neg_root_mean_squared_error",  # Negative because sklearn maximizes scores!
)
train_rmse = -train_scores.mean(axis=1)
valid_rmse = -valid_scores.mean(axis=1)
```

### Pattern A: Underfitting Curve (High Bias — e.g., Degree 1 on Quadratic Data)
```text
RMSE ^
     |  \  Validation RMSE (starts high, falls slightly, plateaus HIGH)
     |   \________________________________________
     |    ----------------------------------------  <-- Tight tiny gap!
     |   / Training RMSE (starts at 0, shoots UP, plateaus HIGH)
     |  /
     +---------------------------------------------> Training Set Size (m)
```
Read every phase carefully:
1. **$m = 1$ or $2$ instances**: A line hits 1 or 2 points *with zero error* $\implies$ **Train RMSE = `0.0`**; meanwhile, generalizing from 1 point fails completely $\implies$ **Valid RMSE is huge**.
2. **$m = 3 \dots 30$**: A straight line cannot fit noisy quadratic points anymore $\implies$ **Train RMSE shoots sharply up**, while **Valid RMSE falls** as parameters stabilize.
3. **Plateau ($m > 40$)**: Both curves **flatten tightly together at a HIGH error plateau**!
- **Golden Diagnostic Rule (Géron p. 157)**: **Adding more training data will NOT fix an underfitting model!** You must increase capacity (higher polynomial degree, richer features, non-linear model).

### Pattern B: Overfitting Curve (High Variance — e.g., Degree 10 Polynomial)
```text
RMSE ^
     |  \
     |   \   Validation RMSE (stays HIGH)
     |    \_____________________________
     |            <== LARGE PERSISTENT GAP ==>
     |       ___________________________
     |  ____/  Training RMSE (stays VERY LOW!)
     +---------------------------------------------> Training Set Size (m)
```
Read every phase carefully:
1. **Training RMSE**: Remains **much lower** than in Pattern A because 10 polynomial parameters bend through small subsets easily.
2. **Validation RMSE**: Drops as $m$ grows, yet sits **far above Training RMSE**—leaving a **large persistent gap**!
- **Golden Diagnostic Rule (Géron p. 159)**:
  1. **Feeding more training data DOES help** (as $m \to \infty$, the validation curve slowly converges down toward the training curve), OR
  2. **Constrain model complexity / Regularize** (Ridge, Lasso, Elastic Net, lower degree, Early Stopping)!

### Remediation Summary Matrix
| Symptom on Learning Curve | Diagnosis | Will More Data Help? | Best Fixes |
| :--- | :--- | :---: | :--- |
| Train & Valid close together, both **HIGH** | **Underfitting (High Bias)** | **NO!** | Increase degree, engineer features, reduce $\alpha$ (or raise `C`), switch to tree/MLP |
| Train **LOW**, Valid **HIGH**, **LARGE GAP** | **Overfitting (High Variance)** | **YES** | Collect more rows, reduce degree, apply **Ridge / Lasso / Elastic Net / Early Stopping** |
| Train & Valid close together, both **LOW** | **Well-Balanced Fit** | Marginal | Deploy and monitor for drift! |

---

## 4. Regularized Linear Models: Taming Variance via Weight Penalties

To let a rich model (e.g., Degree-10 polynomial) capture subtle signal without wildly fitting noise, **penalize large weights in the cost function during training!**

> **Three Universal Laws of Regularization**:
> 1. **Training Cost Only**: Add the penalty ONLY during training optimization. Always evaluate validation/test sets using **unregularized** MSE / RMSE / F1!
> 2. **NEVER Penalize Bias $\theta_0$**: Sums run $i = 1 \dots n$ so $\theta_0$ stays free to center predictions at $\bar{y}$.
> 3. **ALWAYS Scale Inputs First (`StandardScaler`)**: Unscaled small-magnitude features demand huge weights and get unfairly crushed by $L_1/L_2$ penalties!

*(Formula Convention: Formulas below match Géron 2025 Ch. 4 Equations 4-9, 4-11, and 4-13 exactly, using Scikit-Learn's $1/m$ and $2\alpha$ factors so optimal $\alpha$ stays independent of training set size $m$!)*

---

### 1. Ridge Regression ($L_2$ Regularization / Tikhonov Regularization)
Adds the squared $L_2$ norm of feature weights $\mathbf{w} = [\theta_1, \dots, \theta_n]^T$ (Géron Eq. 4-9, p. 160):
$$J_{\text{Ridge}}(\boldsymbol{\theta}) = \text{MSE}(\boldsymbol{\theta}) + \frac{\alpha}{m} \sum_{i=1}^{n} \theta_i^2 = \text{MSE}(\boldsymbol{\theta}) + \frac{\alpha}{m}\|\mathbf{w}\|_2^2$$
*(Note: Some classical textbooks omit $1/m$ or write $+\alpha\frac{1}{2}\sum\theta_i^2$; Scikit-Learn's `Ridge` minimizes $\|\mathbf{X}\mathbf{w}-\mathbf{y}\|_2^2 + \alpha\|\mathbf{w}\|_2^2$, equal to $m \cdot J_{\text{Ridge}}$!)*

- **Hyperparameter $\alpha \ge 0$**:
  - $\alpha = 0$: Unregularized Linear Regression.
  - Moderate $\alpha$: Shrinks weights smoothly toward zero (never exact `0`), stabilizing collinear predictors.
  - $\alpha \to \infty$: Weights $\theta_1 \dots \theta_n \to 0$, collapsing predictions to a horizontal line at $\bar{y}$ (max bias, zero variance).
- **Gradient Descent Weight Decay**:
  $$\mathbf{w} \leftarrow \mathbf{w}\left(1 - \frac{2\eta\alpha}{m}\right) - \eta\nabla_{\mathbf{w}}\text{MSE}$$
  Notice the multiplicative decay $(1 - 2\eta\alpha/m) < 1$ shrinks weights every step!
- **Closed-Form Solution (Géron Eq. 4-10, p. 161)**:
  $$\hat{\boldsymbol{\theta}} = \big(\mathbf{X}^T\mathbf{X} + \alpha\mathbf{A}\big)^{-1}\mathbf{X}^T\mathbf{y}$$
  where $\mathbf{A}$ is the $(n+1)\times(n+1)$ identity matrix with **`0` in the top-left cell** (leaving $\theta_0$ unpenalized!).
  - **Guaranteed Invertibility**: Even if $\mathbf{X}^T\mathbf{X}$ has zero eigenvalues (singularity!), adding $+\alpha\mathbf{A}$ lifts every feature eigenvalue by $+\alpha > 0$, making $(\mathbf{X}^T\mathbf{X} + \alpha\mathbf{A})$ **strictly positive definite and always invertible**!

```python
from sklearn.linear_model import Ridge, RidgeCV, SGDRegressor

ridge_reg = Ridge(alpha=0.1, solver="cholesky")     # Fast Cholesky closed-form
ridge_cv = RidgeCV(alphas=np.logspace(-3, 3, 25))   # Built-in efficient CV tuning
sgd_l2 = SGDRegressor(penalty="l2", alpha=0.1 / m, tol=None, max_iter=1000, eta0=0.01, random_state=42)
```
*(Why `alpha=0.1 / m` in `SGDRegressor`? Because `SGDRegressor` does not divide its $\alpha\|\mathbf{w}\|_2^2$ term by $m$!)*

---

### 2. Lasso Regression ($L_1$ Regularization — Automatic Feature Selection!)
*Least Absolute Shrinkage and Selection Operator* penalizes the $L_1$ norm (Géron Eq. 4-11, p. 162):
$$J_{\text{Lasso}}(\boldsymbol{\theta}) = \text{MSE}(\boldsymbol{\theta}) + 2\alpha \sum_{i=1}^{n} |\theta_i| = \text{MSE}(\boldsymbol{\theta}) + 2\alpha \|\mathbf{w}\|_1$$

**Signature Superpower**: As $\alpha$ grows, Lasso forces less useful feature weights to **EXACT `0.000`**—performing **automatic Feature Selection** and producing a **Sparse Model**!

#### Geometric Proof: Why Diamonds Hit Axes While Circles Don't! (Classic Viva Proof!)
Minimize $\text{MSE}(\theta_1, \theta_2)$ subject to an equivalent weight budget $\|\mathbf{w}\| \le t$:

```text
          L2 Constraint (Ridge: θ₁² + θ₂² ≤ t²)        L1 Constraint (Lasso: |θ₁| + |θ₂| ≤ t)
                        θ₂                                            θ₂
                        │      MSE Ellipses                           │      MSE Ellipses
                    ╭───┼───╮   ╱                                     /\      ╱
                  ╭─┤   │   ├─╮╱  Tangent hit at                    ╱    ╲   ╱  First contact
                 ─┼─┤   ●   ├─┼─  (θ₁ ≠ 0, θ₂ ≠ 0)              ───●──────╲─┼── hits CORNER at
                  ╰─┤   │   ├─╯                                     ╲    ╱  │   (θ₁ = 0, θ₂ > 0)!
                    ╰───┼───╯                                         \/    │
                 ───────┼─────── θ₁                            ───────┼─────┴─── θ₁
                 (Smooth boundary:                             (Sharp axis-aligned corners:
                  rarely hits an axis!)                         sparsity happens naturally!)
```

1. **Constrained Geometry View**: Picture concentric elliptical MSE contours expanding outward from the unregularized OLS minimum until they touch the constraint boundary around the origin:
   - **Ridge ($L_2$ circle)**: $\theta_1^2 + \theta_2^2 \le t^2$ is **perfectly smooth everywhere**. An expanding ellipse touches it at a generic tangent point where *both* $\theta_1 \neq 0$ and $\theta_2 \neq 0$.
   - **Lasso ($L_1$ diamond)**: $|\theta_1| + |\theta_2| \le t$ has **sharp corners pointing straight along the coordinate axes** ($\theta_1 = 0$ or $\theta_2 = 0$). Expanding MSE ellipses collide with a sharp axis corner overwhelmingly more often than a flat face—instantly setting one coordinate to **exact `0`**!
2. **Subgradient / Gutter View (Géron Fig. 4-20 & Eq. 4-12, pp. 163–165)**:
   Compare the penalty derivatives near $\theta_i = 0$:
   - **Ridge**: $\frac{\partial}{\partial \theta_i}(\frac{\alpha}{m}\theta_i^2) = \frac{2\alpha}{m}\theta_i \to \mathbf{0}$. As $\theta_i$ gets small, the shrinkage push vanishes—so weights slow down asymptotically and never hit `0`.
   - **Lasso**: Not differentiable at $\theta_i = 0$, so GD uses the **subgradient vector** with $\text{sign}(\theta_i) \in \{-1, 0, +1\}$:
     $$\mathbf{g}(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}}\text{MSE}(\boldsymbol{\theta}) + 2\alpha \begin{bmatrix} 0 \\ \text{sign}(\theta_1) \\ \vdots \\ \text{sign}(\theta_n) \end{bmatrix}$$
     Here the shrinkage force $\pm 2\alpha$ remains **constant in strength** even when $|\theta_i| = 0.0001$! Weak features get pushed straight onto the zero gutter ($\theta_i = 0$) and stay trapped whenever $|\nabla_{\theta_i}\text{MSE}| < 2\alpha$. *(Because subgradients jump from $-2\alpha$ to $+2\alpha$ across zero, decay the learning rate to stop Lasso GD from bouncing around the optimum!)*

---

### 3. Elastic Net ($L_1 + L_2$ Hybrid — Best of Both Worlds!)
Blends Lasso and Ridge via mix ratio $r \in [0, 1]$ (`l1_ratio` in Scikit-Learn; Géron Eq. 4-13, p. 165):
$$J_{\text{ElasticNet}}(\boldsymbol{\theta}) = \text{MSE}(\boldsymbol{\theta}) + r\Big(2\alpha\sum_{i=1}^n |\theta_i|\Big) + (1 - r)\Big(\frac{\alpha}{m}\sum_{i=1}^n \theta_i^2\Big)$$
- $r = 1 \implies$ pure **Lasso**; $\quad r = 0 \implies$ pure **Ridge**.

#### Empirical Proof: Correlated Features (`X1`, `X2 ≈ X1`) + Pure Noise (`X3`)
Suppose $y = 3x_1 + 3x_2 + \epsilon$ where $x_2 = x_1 + 0.01\eta$ (nearly collinear, like `url_length` & `special_char_count` in Case Study 168!) and $x_3$ is irrelevant noise:

| Model | $\theta_1$ | $\theta_2$ | $\theta_3$ (Noise) | Diagnostic Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Plain Linear (`alpha=0`)** | `+9.973` | `-3.915` | `-0.017` | Massive canceling weights from collinearity! |
| **Ridge (`alpha=10`)** | `+2.793` | `+2.790` | `-0.019` | Splits correlated weight evenly; noise stays nonzero |
| **Lasso (`alpha=0.5`)** | `+5.216` | **`+0.001`** | **`0.000`** | Zeros noise, **erratically discards correlated $x_2$**! |
| **Elastic Net (`alpha=0.5, l1_ratio=0.5`)** | **`+2.328`** | **`+2.329`** | **`0.000`** | **Zeros noise AND shares weight evenly across $(x_1, x_2)$!** |

Furthermore, when $n > m$ (more features than rows), plain Lasso saturates after selecting at most $m$ features, whereas Elastic Net handles $n > m$ smoothly thanks to its strictly convex $L_2$ term!

### Géron's Golden Selection Rule (p. 165)
> *"It is almost always preferable to have at least a little bit of regularization, so generally you should avoid plain linear regression. **Ridge is a good default**, but if you suspect that only a few features are useful, prefer **Lasso or Elastic Net**. In general, **Elastic Net is preferred over Lasso** because Lasso behaves erratically when $n > m$ or when several features are strongly correlated."*

---

## 5. Early Stopping: Regularization for Iterative Learners (Géron pp. 166–167)

Instead of penalizing weights directly, monitor **validation error after every epoch** of an iterative learner (`SGDRegressor`, Gradient Boosting, PyTorch Neural Net) and **halt training the instant validation error hits its minimum and begins climbing!**

```text
  RMSE ^
       | \
       |  \   Validation RMSE ----+---> Starts rising (Overfitting begins!)
       |   \____________________/     <-- STOP & ROLL BACK TO BEST MODEL!
       |    \
       |     \__________________  Training RMSE keeps falling
       +------------------------+-------------------------> Epochs
                             Best Epoch!
```

Geoffrey Hinton famously called Early Stopping **"a beautiful free lunch"** because it prevents overfitting *and* saves compute time simultaneously!
- **Handling Noisy SGD Curves**: Use a **patience** counter (wait $k$ epochs after last improvement before stopping) and **roll back** to the saved `best_model`.
- **Double Descent (Géron p. 166)**: In massively over-parameterized neural networks, validation error sometimes drops *a second time* after rising—active research in deep learning!

```python
from copy import deepcopy
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Exact Géron 2025 pattern (p. 167):
prep = make_pipeline(PolynomialFeatures(degree=90, include_bias=False), StandardScaler())
X_train_p = prep.fit_transform(X_train)
X_valid_p = prep.transform(X_valid)

sgd_reg = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
best_valid_rmse = float("inf")
best_model = None

for epoch in range(500):
    sgd_reg.partial_fit(X_train_p, y_train)
    val_rmse = root_mean_squared_error(y_valid, sgd_reg.predict(X_valid_p))
    if val_rmse < best_valid_rmse:
        best_valid_rmse = val_rmse
        best_model = deepcopy(sgd_reg)  # deepcopy saves weights + hyperparams (clone() wipes weights!)
```

---

## 6. Complete Runnable Experiment: Taming a Degree-10 Polynomial

Try this 20-line experiment to watch Degree 1 (underfit), Degree 10 (overfit), and Ridge/Lasso/ElasticNet in action:

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import root_mean_squared_error

rng = np.random.default_rng(42)
X = 6 * rng.random((200, 1)) - 3
y = 0.5 * X[:, 0] ** 2 + X[:, 0] + 2 + rng.standard_normal(200)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

models = {
    "Deg-1 Linear (Underfit)": LinearRegression(),
    "Deg-10 OLS (Overfit)": make_pipeline(PolynomialFeatures(10, include_bias=False), StandardScaler(), LinearRegression()),
    "Deg-10 RidgeCV": make_pipeline(PolynomialFeatures(10, include_bias=False), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
    "Deg-10 LassoCV": make_pipeline(PolynomialFeatures(10, include_bias=False), StandardScaler(), LassoCV(cv=5, max_iter=10000, random_state=42)),
    "Deg-10 ElasticNetCV": make_pipeline(PolynomialFeatures(10, include_bias=False), StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, max_iter=10000, random_state=42)),
}

for name, mdl in models.items():
    mdl.fit(X_tr, y_tr)
    print(f"{name:22s} | Train RMSE={root_mean_squared_error(y_tr, mdl.predict(X_tr)):.3f} "
          f"| Test RMSE={root_mean_squared_error(y_te, mdl.predict(X_te)):.3f}")
```

**Verified Execution Output**:
```text
Deg-1 Linear (Underfit) | Train RMSE=1.670 | Test RMSE=1.654
Deg-10 OLS (Overfit)    | Train RMSE=1.041 | Test RMSE=1.016
Deg-10 RidgeCV          | Train RMSE=1.052 | Test RMSE=0.973
Deg-10 LassoCV          | Train RMSE=1.066 | Test RMSE=0.968
Deg-10 ElasticNetCV     | Train RMSE=1.064 | Test RMSE=0.969
```
Notice the classic Bias-Variance signature: **regularization slightly raises Train RMSE (`1.041 -> 1.066`, slight bias increase) in exchange for LOWER Test RMSE (`1.016 -> 0.968`, big variance reduction)!**

### Master Regularization Cheat Sheet + Case Study 168 Bridge

| Regularizer | Penalty | Geometry | Automatic Feature Selection? | Closed-Form? | Correlated Features | Scikit-Learn |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Plain Linear** | None | Unconstrained | No | Yes (SVD) | Wild canceling weights | `LinearRegression` |
| **Ridge ($L_2$)** | $+\frac{\alpha}{m}\lVert\mathbf{w}\rVert_2^2$ | Smooth Hypersphere | No (shrinks $\to 0$) | Yes (Cholesky) | Splits weights evenly | `Ridge`, `RidgeCV` |
| **Lasso ($L_1$)** | $+2\alpha\lVert\mathbf{w}\rVert_1$ | Sharp Diamond | **Yes (exact `0`)** | No (coord descent) | Arbitrarily picks 1, zeroes rest | `Lasso`, `LassoCV` |
| **Elastic Net** | $+r(2\alpha)\lVert\mathbf{w}\rVert_1 + (1-r)\frac{\alpha}{m}\lVert\mathbf{w}\rVert_2^2$ | Rounded Diamond | **Yes (exact `0`)** | No (coord descent) | **Groups correlated features!** | `ElasticNet`, `ElasticNetCV` |
| **Early Stopping** | Implicit (stop epoch) | Bounded ball around init | No | No (iterative) | Controlled via patience | `partial_fit` + `deepcopy` |

> **Connection to Case Study 168 (`LogisticRegression(C=1.0)`)**:  
> In Scikit-Learn's `LogisticRegression`, regularization strength is parameterized **inversely** by **`C = 1 / α`**!
> - **Small `C`** (e.g., `C=0.01`) = **STRONG $L_2$ penalty** (higher bias, lower variance).
> - **Large `C`** (e.g., `C=1000`) = **WEAK $L_2$ penalty** (lower bias, higher variance).

---

## 7. High-Probability Viva Questions & Model Answers (10 Questions)

1. **How can `PolynomialFeatures` + `LinearRegression` fit curved data while still being a "linear" model?**
   - *Answer*: It is **non-linear in raw features $x$** (via $x^2, x^3, x_1 x_2$), yet **strictly linear in parameters $\boldsymbol{\theta}$** ($\hat{y} = \boldsymbol{\theta}^T \boldsymbol{\phi}(\mathbf{x})$), keeping MSE convex!
2. **With $n = 10$ features and `PolynomialFeatures(degree=3, include_bias=False)`, how many features are generated?**
   - *Answer*: $\binom{10+3}{3} - 1 = \frac{13 \times 12 \times 11}{6} - 1 = 286 - 1 = \mathbf{285}$ features (including cross-product interactions!).
3. **Why use `include_bias=False` and `StandardScaler()` after `PolynomialFeatures`?**
   - *Answer*: `include_bias=False` avoids duplicating `LinearRegression`'s `intercept_`. `StandardScaler()` is essential after expansion because high powers ($x^{10}$) dwarf $x^1$ by orders of magnitude.
4. **State the Bias-Variance Decomposition formula and explain each term with the archer analogy.**
   - *Answer*: $\mathbb{E}[(y - \hat{f})^2] = \text{Bias}^2 + \text{Variance} + \sigma_\epsilon^2$. High Bias is arrows clustered tightly off-target (underfitting from wrong assumptions); High Variance is arrows scattered wildly across the board (overfitting to training noise); $\sigma_\epsilon^2$ is irreducible measurement noise.
5. **How do you read Underfitting vs. Overfitting from a Learning Curve, and when does more data help?**
   - *Answer*: **Underfitting**: Train and Validation RMSE plateau close together at a **high** error—**more data does NOT help**; increase complexity! **Overfitting**: Train RMSE stays low while Validation RMSE stays much higher with a **large persistent gap**—**more data DOES help** (or regularize!).
6. **Why do we NEVER regularize $\theta_0$ and ALWAYS scale features before Ridge/Lasso?**
   - *Answer*: Penalizing $\theta_0$ pulls predictions toward `0` instead of $\bar{y}$. Scaling ensures $L_1$/$L_2$ penalties treat all features symmetrically regardless of units.
7. **Prove geometrically why Lasso ($L_1$) yields exact zeros while Ridge ($L_2$) does not.**
   - *Answer*: The $L_1$ budget ($|\theta_1|+|\theta_2|\le t$) is a **diamond with sharp corners on coordinate axes**, whereas the $L_2$ budget ($\theta_1^2+\theta_2^2\le t^2$) is a **smooth circle**. Expanding MSE ellipses strike the $L_1$ axis corners far more often, setting coordinates to exact `0`. Equivalently, the $L_1$ subgradient $\pm 2\alpha$ stays constant near zero whereas the $L_2$ gradient $\frac{2\alpha}{m}\theta_i \to 0$.
8. **Why is Elastic Net generally preferred over plain Lasso?**
   - *Answer*: With correlated features, Lasso arbitrarily keeps one and drops the others; with $n > m$, Lasso selects at most $m$ features. Elastic Net's $L_2$ term groups correlated predictors stably while keeping $L_1$ feature selection!
9. **In Early Stopping (`SGDRegressor`), why use `copy.deepcopy(sgd_reg)` instead of `clone(sgd_reg)`?**
   - *Answer*: `clone()` strips all learned parameters (`coef_`, `intercept_`) and keeps only hyperparameters; `deepcopy()` snapshots the exact trained weights at the lowest validation RMSE epoch!
10. **How does `C` in Case Study 168's `LogisticRegression(C=1.0)` relate to Ridge's `alpha`?**
    - *Answer*: `C = 1 / alpha` is the **inverse** regularization strength—smaller `C` applies stronger $L_2$ shrinkage (higher bias, lower variance), while larger `C` weakens regularization.
