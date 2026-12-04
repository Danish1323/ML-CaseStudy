# Module IV (Part 1): Linear Regression, Normal Equation & Gradient Descent

> **Syllabus Alignment**: *Module IV — Supervised Learning: Regression (Linear Regression, Cost Optimization, Gradient Descent).*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 4: Training Models** (*Linear Regression*, *The Normal Equation*, *Computational Complexity*, *Gradient Descent*, pp. 135–152).  
> **Case Study Connection**: [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb) — Case Study 168 (*Logistic Regression computes the linear score $z = \boldsymbol{\theta}^T \mathbf{x}$ before applying a Sigmoid $\sigma(z)$, inheriting the exact same gradient optimization, condition-number scaling sensitivity, and multicollinearity behavior!*).

---

## 1. Linear Regression: Equation, Matrix Form & Geometric Intuition

Linear Regression predicts a continuous scalar target $\hat{y} \in \mathbb{R}$ as a weighted linear combination of input features plus a **bias (intercept) term** $\theta_0$ (Géron Equations 4-1 to 4-3, pp. 136–137):

$$\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$$

### Vectorized Form (Single Instance vs. Batch Matrix)
Prepend a dummy feature $x_0 = 1$ to every instance so the intercept $\theta_0$ folds neatly into one inner product:
$$\mathbf{x} = \begin{bmatrix} 1 \\ x_1 \\ \vdots \\ x_n \end{bmatrix} \in \mathbb{R}^{n+1}, \qquad \boldsymbol{\theta} = \begin{bmatrix} \theta_0 \\ \theta_1 \\ \vdots \\ \theta_n \end{bmatrix} \in \mathbb{R}^{n+1} \quad \Longrightarrow \quad \hat{y} = h_{\boldsymbol{\theta}}(\mathbf{x}) = \boldsymbol{\theta}^T \mathbf{x}$$

Stack all $m$ training instances as rows inside the **design matrix** $\mathbf{X} \in \mathbb{R}^{m \times (n+1)}$ (created in Scikit-Learn via `from sklearn.preprocessing import add_dummy_feature`, Géron p. 139):
$$\mathbf{X} = \begin{bmatrix}
1 & x_1^{(1)} & \dots & x_n^{(1)} \\
1 & x_1^{(2)} & \dots & x_n^{(2)} \\
\vdots & \vdots & \ddots & \vdots \\
1 & x_1^{(m)} & \dots & x_n^{(m)}
\end{bmatrix}, \qquad \hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\theta} \in \mathbb{R}^m$$

### Two Complementary Geometric Interpretations (0 to 100!)

1. **In Feature–Target Space ($\mathbb{R}^{n+1}$)**:
   - For $n = 1$: fitting a **straight line** $\hat{y} = \theta_0 + \theta_1 x_1$ minimizing the sum of squared *vertical* residuals $e^{(i)} = \hat{y}^{(i)} - y^{(i)}$.
   - For $n = 2$: fitting a flat **2D plane** through a 3D scatter cloud.
   - For general $n$: fitting an $n$-dimensional **affine hyperplane** in $\mathbb{R}^{n+1}$.
2. **In Sample Space ($\mathbb{R}^m$) — Orthogonal Projection!**:
   - Look at $\hat{\mathbf{y}} = \mathbf{X}\boldsymbol{\theta} = \theta_0 \mathbf{c}_0 + \theta_1 \mathbf{c}_1 + \dots + \theta_n \mathbf{c}_n$. Every possible prediction vector $\hat{\mathbf{y}}$ is a linear combination of the columns of $\mathbf{X}$, so $\hat{\mathbf{y}}$ MUST live inside the **column space** $\text{Col}(\mathbf{X}) \subset \mathbb{R}^m$.
   - Usually the observed vector $\mathbf{y} \in \mathbb{R}^m$ floats *outside* $\text{Col}(\mathbf{X})$ due to noise or non-linearity.
   - Minimizing $\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2$ finds the shadow vector $\hat{\mathbf{y}} \in \text{Col}(\mathbf{X})$ closest in Euclidean length to $\mathbf{y}$—which by basic geometry is the **orthogonal projection** of $\mathbf{y}$ onto $\text{Col}(\mathbf{X})$!
   - Therefore, the residual error vector $\mathbf{e} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\theta}}$ must stand **perpendicular (orthogonal) to every column of $\mathbf{X}$**:
     $$\mathbf{X}^T(\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\theta}}) = \mathbf{0} \quad \Longleftrightarrow \quad \mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\theta}} = \mathbf{X}^T\mathbf{y}$$
     *That single perpendicular-shadow insight directly yields the Normal Equation!*

---

## 2. The MSE Cost Surface & Mathematical Proof of Convexity

While Regression models are typically *evaluated* on **RMSE** (same units as $y$), they are *trained* by minimizing **Mean Squared Error (MSE)** (Géron Eq. 4-4, p. 138):

$$\text{MSE}(\boldsymbol{\theta}) = J(\boldsymbol{\theta}) = \frac{1}{m} \sum_{i=1}^{m} \left(\boldsymbol{\theta}^T \mathbf{x}^{(i)} - y^{(i)}\right)^2 = \frac{1}{m} \|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2$$

### Three Reasons We Optimize MSE Instead of RMSE or MAE During Training
1. **Identical Minimizer to RMSE**: Since $\sqrt{u}$ is strictly monotonically increasing on $u \ge 0$, any $\boldsymbol{\theta}^*$ minimizing $\text{MSE}(\boldsymbol{\theta})$ automatically minimizes $\text{RMSE}(\boldsymbol{\theta}) = \sqrt{\text{MSE}(\boldsymbol{\theta})}$, without dragging a messy square-root chain rule into every gradient!
2. **Smooth Differentiability**: Mean Absolute Error ($\frac{1}{m}\sum |\hat{y}^{(i)} - y^{(i)}|$) has a sharp V-shaped corner at $0$ where its derivative is undefined; MSE is infinitely differentiable ($C^\infty$) with a **Lipschitz continuous gradient** (Géron Footnote 2, p. 144).
3. **Maximum Likelihood Equivalence**: Under additive i.i.d. Gaussian measurement noise $y^{(i)} = \boldsymbol{\theta}^T \mathbf{x}^{(i)} + \epsilon^{(i)}$ where $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, maximizing the log-likelihood $\sum_{i=1}^m \log p(y^{(i)} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta})$ reduces algebraically to minimizing $\text{MSE}(\boldsymbol{\theta})$!

### Proof That MSE Has ZERO Local Minima (Convex Bowl Theorem)
Compute the **Hessian matrix** (matrix of second-order partial derivatives) of $J(\boldsymbol{\theta})$:
$$\mathbf{H} = \nabla_{\boldsymbol{\theta}}^2 \text{MSE}(\boldsymbol{\theta}) = \frac{2}{m} \mathbf{X}^T \mathbf{X}$$
For *any* nonzero vector $\mathbf{v} \in \mathbb{R}^{n+1}$:
$$\mathbf{v}^T \mathbf{H} \mathbf{v} = \frac{2}{m} \mathbf{v}^T \mathbf{X}^T \mathbf{X} \mathbf{v} = \frac{2}{m} \|\mathbf{X}\mathbf{v}\|_2^2 \ge 0$$
Because $\mathbf{H}$ is **positive semi-definite** everywhere, $J(\boldsymbol{\theta})$ is **convex**: a chord joining any two points on the surface never dips below the surface (Géron p. 144). When $\mathbf{X}$ has full column rank, $\mathbf{H}$ is strictly positive definite ($\mathbf{v}^T \mathbf{H} \mathbf{v} > 0$) $\implies$ **a unique global minimum, ZERO local minima, ZERO saddle traps!**

---

## 3. Approach 1: Closed-Form Exact Solution — Normal Equation & SVD

### Full Matrix Calculus Derivation of the Normal Equation
Expand $J(\boldsymbol{\theta})$ cleanly:
$$J(\boldsymbol{\theta}) = \frac{1}{m}(\mathbf{X}\boldsymbol{\theta} - \mathbf{y})^T(\mathbf{X}\boldsymbol{\theta} - \mathbf{y}) = \frac{1}{m}\Big(\boldsymbol{\theta}^T \mathbf{X}^T \mathbf{X} \boldsymbol{\theta} - 2\mathbf{y}^T \mathbf{X}\boldsymbol{\theta} + \mathbf{y}^T\mathbf{y}\Big)$$
*(Using the scalar symmetry $\mathbf{y}^T \mathbf{X}\boldsymbol{\theta} = (\mathbf{y}^T \mathbf{X}\boldsymbol{\theta})^T = \boldsymbol{\theta}^T \mathbf{X}^T \mathbf{y}$.)*

Differentiate with respect to $\boldsymbol{\theta}$ (using $\nabla_{\boldsymbol{\theta}}(\boldsymbol{\theta}^T \mathbf{A} \boldsymbol{\theta}) = 2\mathbf{A}\boldsymbol{\theta}$ for symmetric $\mathbf{A} = \mathbf{X}^T\mathbf{X}$, and $\nabla_{\boldsymbol{\theta}}(\mathbf{b}^T\boldsymbol{\theta}) = \mathbf{b}$):
$$\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \frac{1}{m}\Big(2\mathbf{X}^T\mathbf{X}\boldsymbol{\theta} - 2\mathbf{X}^T\mathbf{y}\Big) = \frac{2}{m}\mathbf{X}^T(\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$$

Set the gradient equal to $\mathbf{0}$ at the global minimum $\hat{\boldsymbol{\theta}}$:
$$\mathbf{X}^T\mathbf{X}\hat{\boldsymbol{\theta}} = \mathbf{X}^T\mathbf{y} \quad \Longrightarrow \quad \hat{\boldsymbol{\theta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$$
*(Géron Equation 4-5, p. 138!)*

### Hand-Worked Normal Equation Example (3-Point Dataset)
Fit a line $\hat{y} = \theta_0 + \theta_1 x$ through 3 points: $(1, 2),\; (2, 3),\; (3, 7)$. Build $\mathbf{X}$ (prepending $x_0=1$) and $\mathbf{y}$:
$$\mathbf{X} = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix}, \qquad \mathbf{y} = \begin{bmatrix} 2 \\ 3 \\ 7 \end{bmatrix}$$

1. **Compute $\mathbf{X}^T\mathbf{X}$**:
   $$\mathbf{X}^T\mathbf{X} = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 2 & 3 \end{bmatrix}\begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \end{bmatrix} = \begin{bmatrix} 3 & 6 \\ 6 & 14 \end{bmatrix}$$
2. **Invert the $2 \times 2$ matrix** ($\det = 3(14) - 6(6) = 42 - 36 = 6$):
   $$(\mathbf{X}^T\mathbf{X})^{-1} = \frac{1}{6}\begin{bmatrix} 14 & -6 \\ -6 & 3 \end{bmatrix} = \begin{bmatrix} 7/3 & -1 \\ -1 & 1/2 \end{bmatrix}$$
3. **Compute $\mathbf{X}^T\mathbf{y}$**:
   $$\mathbf{X}^T\mathbf{y} = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 2 & 3 \end{bmatrix}\begin{bmatrix} 2 \\ 3 \\ 7 \end{bmatrix} = \begin{bmatrix} 2 + 3 + 7 \\ 2 + 6 + 21 \end{bmatrix} = \begin{bmatrix} 12 \\ 29 \end{bmatrix}$$
4. **Solve $\hat{\boldsymbol{\theta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$**:
   $$\hat{\boldsymbol{\theta}} = \begin{bmatrix} 7/3 & -1 \\ -1 & 1/2 \end{bmatrix}\begin{bmatrix} 12 \\ 29 \end{bmatrix} = \begin{bmatrix} 28 - 29 \\ -12 + 14.5 \end{bmatrix} = \begin{bmatrix} \mathbf{-1.0} \\ \mathbf{2.5} \end{bmatrix}$$
   Exact least-squares line: $\hat{y} = -1.0 + 2.5x$!

### Why Scikit-Learn's `LinearRegression` Uses SVD Pseudoinverse Instead of $(\mathbf{X}^T\mathbf{X})^{-1}$
**What breaks the Normal Equation?**
Whenever $\mathbf{X}^T\mathbf{X}$ is **singular** (non-invertible)—which happens if $m < n + 1$ (more features than rows) OR if any feature is redundant/collinear (like `temp_C` + `temp_F` or the Dummy Variable Trap in Module III Part 1)—`np.linalg.inv(X.T @ X)` throws `LinAlgError: Singular matrix`! Even when nearly collinear, squaring $\mathbf{X}$ squares the numerical condition number ($\kappa(\mathbf{X}^T\mathbf{X}) = \kappa(\mathbf{X})^2$), magnifying floating-point rounding errors!

Instead, `sklearn.linear_model.LinearRegression` calls `scipy.linalg.lstsq()`, which computes the **Moore–Penrose Pseudoinverse $\mathbf{X}^+$ via Singular Value Decomposition (SVD)** (Géron p. 141):
$$\mathbf{X} = \mathbf{U}\,\mathbf{\Sigma}\,\mathbf{V}^T \quad \Longrightarrow \quad \hat{\boldsymbol{\theta}} = \mathbf{X}^+ \mathbf{y} = \mathbf{V}\,\mathbf{\Sigma}^+\,\mathbf{U}^T\,\mathbf{y}$$
- To build $\mathbf{\Sigma}^+$: take diagonal matrix $\mathbf{\Sigma}$, zero out any singular values $\sigma_i$ smaller than threshold `rcond`, invert all nonzero singular values ($1/\sigma_i$), and transpose $\mathbf{\Sigma}$.
- **Why SVD wins**: (1) **Always defined**, even when $m < n$ or columns are duplicated; (2) returns the unique **minimum $L_2$-norm solution** among infinite solutions; (3) avoids squaring condition numbers; (4) runs in $O(m \cdot n^2)$ rather than $O(n^{2.4}\text{–}n^3)$!

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import add_dummy_feature

# Géron Ch. 4 (pp. 139–141): Normal Equation vs. SVD Pseudoinverse vs. LinearRegression
rng = np.random.default_rng(seed=42)
X = 2 * rng.random((200, 1))
y = 4 + 3 * X + rng.standard_normal((200, 1))
X_b = add_dummy_feature(X)

theta_normal = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y     # Fails if singular!
theta_svd = np.linalg.pinv(X_b) @ y                        # Always works!

lin_reg = LinearRegression().fit(X, y)
print("Intercept:", lin_reg.intercept_, "Slope:", lin_reg.coef_)
```

---

## 4. Approach 2: Iterative Optimization — Gradient Descent (With Hand-Calculated Trace!)

When $n = 100{,}000$ features (e.g., high-dimensional URL character n-grams or polynomial expansions), SVD's $O(m n^2)$ cost explodes. **Gradient Descent (GD)** steps around matrix inversion altogether!

### Intuition: The Blindfolded Hiker in Dense Fog (Géron p. 142)
Imagine standing blindfolded on a foggy mountain valley trying to walk to the lowest point. You feel the **slope under your feet** ($\nabla_{\boldsymbol{\theta}}\text{MSE}$) and take a downhill step opposite the gradient, scaled by **learning rate $\eta$**:

$$\boldsymbol{\theta}^{(\text{next})} = \boldsymbol{\theta} - \eta \,\nabla_{\boldsymbol{\theta}}\text{MSE}(\boldsymbol{\theta})$$

Applying the chain rule to $\text{MSE}(\boldsymbol{\theta}) = \frac{1}{m}\sum_{i=1}^m (\boldsymbol{\theta}^T\mathbf{x}^{(i)} - y^{(i)})^2$ gives the partial derivative for parameter $\theta_j$ and the vectorized gradient vector (Géron Equations 4-6 & 4-7, pp. 145–146):
$$\frac{\partial}{\partial \theta_j} \text{MSE}(\boldsymbol{\theta}) = \frac{2}{m} \sum_{i=1}^{m} \left(\boldsymbol{\theta}^T\mathbf{x}^{(i)} - y^{(i)}\right) x_j^{(i)} \quad \Longrightarrow \quad \nabla_{\boldsymbol{\theta}}\text{MSE}(\boldsymbol{\theta}) = \frac{2}{m}\mathbf{X}^T(\mathbf{X}\boldsymbol{\theta} - \mathbf{y})$$

---

### Complete Hand-Calculated Gradient Descent Iteration (2-Point Dataset!)

Let's execute **Batch Gradient Descent entirely by hand** on a crisp 2-point dataset ($m = 2$, $n = 1$ feature):
- **Point 1**: $(x^{(1)} = 1,\; y^{(1)} = 3)$ $\implies \mathbf{x}^{(1)} = [1,\; 1]^T$
- **Point 2**: $(x^{(2)} = 3,\; y^{(2)} = 5)$ $\implies \mathbf{x}^{(2)} = [1,\; 3]^T$
*(Note: The exact line passing through both points is $y = 2 + 1x$, so optimal $\boldsymbol{\theta}^* = [2.0,\; 1.0]^T$ with $\text{MSE}^* = 0$!)*

Initialize at $\boldsymbol{\theta}^{(0)} = [0.0,\; 0.0]^T$ and fix learning rate $\eta = \mathbf{0.1}$. Notice $\frac{2}{m} = \frac{2}{2} = 1$, keeping arithmetic clean!

#### Step 0 $\to$ 1 (At $\theta_0 = 0.0,\; \theta_1 = 0.0$)
1. **Predictions**: $\hat{y}^{(1)} = 0 + 0(1) = 0.0$, $\quad \hat{y}^{(2)} = 0 + 0(3) = 0.0$
2. **Errors** ($e^{(i)} = \hat{y}^{(i)} - y^{(i)}$): $e^{(1)} = 0 - 3 = -3.0$, $\quad e^{(2)} = 0 - 5 = -5.0$
3. **Current Cost**:
   $$\text{MSE}^{(0)} = \frac{(-3.0)^2 + (-5.0)^2}{2} = \frac{9 + 25}{2} = \mathbf{17.0000}$$
4. **Partial Derivatives**:
   - $\dfrac{\partial \text{MSE}}{\partial \theta_0} = (-3.0)(1) + (-5.0)(1) = \mathbf{-8.0}$
   - $\dfrac{\partial \text{MSE}}{\partial \theta_1} = (-3.0)(1) + (-5.0)(3) = -3.0 - 15.0 = \mathbf{-18.0}$
5. **Update Weights** ($\theta_j^{(1)} = \theta_j^{(0)} - 0.1 \cdot g_j$):
   - $\theta_0^{(1)} = 0.0 - 0.1(-8.0) = \mathbf{0.80}$
   - $\theta_1^{(1)} = 0.0 - 0.1(-18.0) = \mathbf{1.80}$

#### Step 1 $\to$ 2 (At $\theta_0 = 0.80,\; \theta_1 = 1.80$)
1. **Predictions**: $\hat{y}^{(1)} = 0.80 + 1.80(1) = 2.60$, $\quad \hat{y}^{(2)} = 0.80 + 1.80(3) = 6.20$
2. **Errors**: $e^{(1)} = 2.60 - 3.0 = -0.40$, $\quad e^{(2)} = 6.20 - 5.0 = +1.20$
3. **Current Cost**:
   $$\text{MSE}^{(1)} = \frac{(-0.40)^2 + (1.20)^2}{2} = \frac{0.16 + 1.44}{2} = \mathbf{0.8000} \quad (\text{95.3\% error drop in 1 step!})$$
4. **Partial Derivatives**:
   - $\dfrac{\partial \text{MSE}}{\partial \theta_0} = (-0.40)(1) + (1.20)(1) = \mathbf{+0.80}$
   - $\dfrac{\partial \text{MSE}}{\partial \theta_1} = (-0.40)(1) + (1.20)(3) = -0.40 + 3.60 = \mathbf{+3.20}$
   *(Gradient flipped positive because $\theta_1 = 1.80$ overshot $1.0$, so GD pulls $\theta_1$ back down!)*
5. **Update Weights**:
   - $\theta_0^{(2)} = 0.80 - 0.1(0.80) = \mathbf{0.72}$
   - $\theta_1^{(2)} = 1.80 - 0.1(3.20) = \mathbf{1.48}$

#### Step 2 $\to$ 3 (At $\theta_0 = 0.72,\; \theta_1 = 1.48$)
1. **Predictions**: $\hat{y}^{(1)} = 0.72 + 1.48(1) = 2.20$, $\quad \hat{y}^{(2)} = 0.72 + 1.48(3) = 5.16$
2. **Errors**: $e^{(1)} = 2.20 - 3.0 = -0.80$, $\quad e^{(2)} = 5.16 - 5.0 = +0.16$
3. **Current Cost**:
   $$\text{MSE}^{(2)} = \frac{(-0.80)^2 + (0.16)^2}{2} = \frac{0.64 + 0.0256}{2} = \mathbf{0.3328}$$
4. **Partial Derivatives**:
   - $\dfrac{\partial \text{MSE}}{\partial \theta_0} = (-0.80)(1) + (0.16)(1) = \mathbf{-0.64}$
   - $\dfrac{\partial \text{MSE}}{\partial \theta_1} = (-0.80)(1) + (0.16)(3) = -0.80 + 0.48 = \mathbf{-0.32}$
5. **Update Weights**:
   - $\theta_0^{(3)} = 0.72 - 0.1(-0.64) = \mathbf{0.784}$
   - $\theta_1^{(3)} = 1.48 - 0.1(-0.32) = \mathbf{1.512}$

#### Trajectory Summary & Convergence Dynamics
| Iteration | $\theta_0$ | $\theta_1$ | Predictions $(\hat{y}_1, \hat{y}_2)$ | MSE | Gradient $(\partial_0, \partial_1)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.000` | `0.000` | `(0.000, 0.000)` | **`17.0000`** | `(-8.000, -18.000)` |
| **1** | `0.800` | `1.800` | `(2.600, 6.200)` | **`0.8000`** | `(+0.800, +3.200)` |
| **2** | `0.720` | `1.480` | `(2.200, 5.160)` | **`0.3328`** | `(-0.640, -0.320)` |
| **3** | `0.784` | `1.512` | `(2.296, 5.320)` | **`0.2990`** | `(-0.384, +0.256)` |
| **$\infty$** | **`2.000`** | **`1.000`** | `(3.000, 5.000)` | **`0.0000`** | `(0.000, 0.000)` |

### Learning Rate Regimes, Condition Number & Stopping Rule
- **$\eta$ too small ($\eta = 0.0001$)**: Steps crawl; wastes thousands of epochs.
- **$\eta$ too large ($\eta = 0.25$ on this dataset!)**: Steps overshoot to the opposite side *higher* than before, oscillating wildly and diverging to $\infty$ / `NaN`! *(Exact quadratic stability criterion: $\eta < 2 / \lambda_{\max}(\mathbf{H})$.)*
- **Why Feature Scaling Makes GD Dramatically Faster**: Look at Case Study 168's actual dataset ([data/phishing_urls.csv](file:///Users/danishshaikh1423/ML%20Case%20Study/data/phishing_urls.csv)):
  - Raw $\mathbf{X}^T\mathbf{X}$ condition number $\kappa = \lambda_{\max} / \lambda_{\min} = \mathbf{1.94 \times 10^8}$ (an impossible 194-million-to-1 canyon!).
  - After `StandardScaler()`, $\kappa$ collapses to **`122.23`**—a **1.58 million× improvement** in conditioning, turning an extreme zig-zag trench into a smooth bowl!
- **Stopping Rule & Convergence Rate**: Interrupt training when $\|\nabla_{\boldsymbol{\theta}}\text{MSE}(\boldsymbol{\theta})\|_2 < \epsilon$ (tolerance). On smooth convex MSE, Batch GD requires **$O(1/\epsilon)$** iterations (10× tighter tolerance $\implies$ ~10× longer training, Géron p. 148).

---

## 5. Batch vs. Stochastic vs. Mini-Batch Gradient Descent (With Code!)

```text
  Parameter Space Paths Toward Global Minimum (*):
  
    Batch GD                 Stochastic GD (SGD)         Mini-Batch GD
    (Smooth direct walk)     (Wild erratic bouncing)     (Smoother, tight orbit)
         \                        \/\/                       \~\
          \                        /\/                        ~\
           * (stops dead on)       (*) (hovers around)          (*) (closer orbit)
```

### 1. Batch Gradient Descent (Full-Batch GD)
Computes the exact gradient across **all $m$ instances** at every step:
```python
eta = 0.1
n_epochs = 1000
m = len(X_b)
rng = np.random.default_rng(seed=42)
theta = rng.standard_normal((X_b.shape[1], 1))

for epoch in range(n_epochs):
    gradients = 2 / m * X_b.T @ (X_b @ theta - y)
    theta = theta - eta * gradients
```
- *Strengths*: Zero variance, smooth convergence, stops exactly at the minimum. Scales linearly in $n$ ($O(m \cdot n)$ per epoch).
- *Weakness*: Slow per update when $m$ is millions of rows; requires whole dataset in RAM.

### 2. Stochastic Gradient Descent (SGD)
Picks **1 random instance** $(\mathbf{x}^{(i)}, y^{(i)})$ per step:
$$\mathbf{g}^{(i)} = 2\,\mathbf{x}^{(i)}\big(\boldsymbol{\theta}^T\mathbf{x}^{(i)} - y^{(i)}\big) \qquad (\text{Do NOT divide by } m!)$$
- *Strengths*: $O(n)$ per step—blazingly fast for massive $m$; supports **out-of-core** streaming (1 row in memory at a time); stochastic noise helps **jump out of shallow local minima** in non-convex problems (neural nets!).
- *Weakness*: Never settles completely at the minimum unless you decay $\eta$ via a **learning schedule** (simulated annealing, Géron p. 149).
- **CRITICAL IID Requirement (Géron p. 150)**: Rows MUST be **shuffled / Independent and Identically Distributed (IID)**. If rows are sorted by label (`500` Legit first, `500` Phishing second), SGD chases Legit then forgets it completely while chasing Phishing!

```python
# Géron Ch. 4 SGD with Inverse-Time Learning Schedule (p. 149)
n_epochs = 50
t0, t1 = 5, 50
def learning_schedule(t):
    return t0 / (t + t1)

theta = rng.standard_normal((X_b.shape[1], 1))
for epoch in range(n_epochs):
    for iteration in range(m):
        idx = rng.integers(m)
        xi = X_b[idx : idx + 1]
        yi = y[idx : idx + 1]
        gradients = 2 * xi.T @ (xi @ theta - yi)
        eta = learning_schedule(epoch * m + iteration)
        theta = theta - eta * gradients
```

### 3. Mini-Batch Gradient Descent (The Deep Learning Standard!)
Computes gradients on small random **mini-batches** of size $B \in \{32, 64, 128, 256\}$:
```python
batch_size = 32
for epoch in range(n_epochs):
    perm = rng.permutation(m)       # Shuffle every epoch to guarantee IID!
    X_shuf, y_shuf = X_b[perm], y[perm]
    for start in range(0, m, batch_size):
        Xb = X_shuf[start : start + batch_size]
        yb = y_shuf[start : start + batch_size]
        gradients = 2 / len(Xb) * Xb.T @ (Xb @ theta - yb)
        eta = learning_schedule(epoch * (m // batch_size) + start // batch_size)
        theta = theta - eta * gradients
```
- **Why Mini-Batch Rules GPU/PyTorch Training**: Combines low-variance smooth paths with **hardware SIMD/GPU matrix-multiplication vectorization** and out-of-core streaming!

### Scikit-Learn `SGDRegressor`: `fit()` vs. `warm_start=True` vs. `partial_fit()` (Géron pp. 150–151)
```python
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sgd_pipe = make_pipeline(
    StandardScaler(),
    SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01, n_iter_no_change=100, random_state=42),
)
sgd_pipe.fit(X_train, y_train.ravel())  # .ravel() flattens 2D (m, 1) -> 1D (m,)
```
- **`fit()`**: Resets learned parameters and resets internal schedule step counter `t_` back to `0`.
- **`warm_start=True` + `fit()`**: Preserves existing weights when calling `fit()` again, still honoring `max_iter` and `tol`.
- **`partial_fit(X_batch, y_batch)`**: Runs **one incremental epoch/batch** while preserving *both* weights and the schedule counter `t_`—essential for online streaming and Early Stopping!

---

## 6. Master Computational Complexity Comparison ($m$ Samples vs. $n$ Features)

From Géron Table 4-1 (p. 152) and Section "Computational Complexity" (p. 141):

| Algorithm | Training Complexity | Large $m$? | Large $n$? | Out-of-Core? | Scaling Required? | Scikit-Learn |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Normal Equation** | $O(m n^2) + O(n^{2.4}\text{–}n^3)$ | **Fast** ($O(m)$) | **Very Slow** ($n^3$!) | No | No | Manual NumPy |
| **SVD Pseudoinverse** | $O(m \cdot n^2)$ *(for $m \ge n$)* | **Fast** ($O(m)$) | **Slow** ($n^2$!) | No | Recommended | `LinearRegression` |
| **Batch GD** | $O(\text{epochs} \cdot m \cdot n)$ | **Slow** per step | **Fast** ($O(n)$!) | No | **YES** | Custom loop |
| **Stochastic GD** | $O(\text{epochs} \cdot m \cdot n)$ *($O(n)$/step)* | **Fast** | **Fast** ($O(n)$!) | **Yes** | **YES** | `SGDRegressor` |
| **Mini-Batch GD** | $O(\text{epochs} \cdot m \cdot n)$ *(GPU-fast)* | **Fast** | **Fast** ($O(n)$!) | **Yes** | **YES** | PyTorch `DataLoader` / `partial_fit` |

- **Doubling Rule (Géron p. 141)**: Doubling features $n \to 2n$ slows the Normal Equation by **5.3× to 8×**, SVD by **4×**, and Gradient Descent by just **2×**!
- **Inference Complexity**: All 5 algorithms produce a weight vector $\hat{\boldsymbol{\theta}}$ with identical **$O(k \cdot n)$** prediction time on $k$ new instances!

---

## 7. Evaluating Regression Models: MSE, RMSE, MAE, $R^2$ & Adjusted $R^2$

Once your model predicts $\hat{y}^{(i)}$, how do you score it? Keep these five metrics crystal clear:

| Metric | Formula | Units | Outlier Sensitivity | Best Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **MSE** | $\frac{1}{m}\sum_{i=1}^m (\hat{y}^{(i)} - y^{(i)})^2$ | $y^2$ | Very High | Training optimization objective |
| **RMSE** | $\sqrt{\frac{1}{m}\sum_{i=1}^m (\hat{y}^{(i)} - y^{(i)})^2}$ | Same as $y$ | High | Standard regression reporting (`root_mean_squared_error`) |
| **MAE** | $\frac{1}{m}\sum_{i=1}^m \lvert \hat{y}^{(i)} - y^{(i)} \rvert$ | Same as $y$ | **Low (Robust)** | Heavy-tailed targets with extreme outliers |
| **$R^2$ Score** | $1 - \dfrac{\sum (y^{(i)} - \hat{y}^{(i)})^2}{\sum (y^{(i)} - \bar{y})^2}$ | Dimensionless ($-\infty, 1]$) | Medium | Fraction of target variance explained by model |
| **Adjusted $R^2$** | $1 - (1 - R^2)\dfrac{m - 1}{m - n - 1}$ | Dimensionless | Medium | Comparing models with **different numbers of features $n$** |

- **Why $R^2$ Can Be Misleading (Classic Viva Question!)**: Adding *any* useless random noise feature can never decrease training $R^2$—it almost always nudges $R^2$ slightly upward! **Adjusted $R^2$** divides residual error by degrees of freedom $(m - n - 1)$, so useless features actually **lower** Adjusted $R^2$!
- **Negative $R^2$?** Yes! If a poorly tuned model (e.g., wrong learning rate or terrible test extrapolation) performs *worse* than simply predicting the constant mean $\bar{y}$, then $\text{SS}_{\text{res}} > \text{SS}_{\text{tot}} \implies R^2 < 0$.

### End-to-End Verification Script (Normal Equation vs. SVD vs. Batch GD Trace)
```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import add_dummy_feature

# Verify our 2-point hand-calculated Batch GD trace!
X_2pt = np.array([[1.0], [3.0]])
y_2pt = np.array([3.0, 5.0])
X_b = add_dummy_feature(X_2pt)

theta = np.zeros(2)
eta = 0.1
for epoch in range(100):
    err = X_b @ theta - y_2pt
    if epoch < 4:
        print(f"Epoch {epoch}: theta={theta.round(3)}, MSE={np.mean(err**2):.4f}")
    theta = theta - eta * (2 / len(X_b)) * (X_b.T @ err)

lin_reg = LinearRegression().fit(X_2pt, y_2pt)
print("GD after 100 epochs:", theta.round(4), "| Exact SVD:", [lin_reg.intercept_, lin_reg.coef_[0]])
```

---

## 8. Classical Assumptions, Residual Diagnostics & Case Study 168 Connection

Check these **5 Assumptions (LINE + No Multicollinearity)** whenever interpreting linear models:

| Assumption | Meaning | Diagnostic Plot / Test | Remediation (Module III/IV Tools) |
| :--- | :--- | :--- | :--- |
| **1. Linearity** | True $\mathbb{E}[y \mid \mathbf{x}]$ is linear in $\boldsymbol{\theta}$ | **Residuals vs. Fitted** shows clear curve / bow | `PolynomialFeatures`, `log`, `rbf_kernel` |
| **2. Independence** | Errors $e^{(i)}$ are uncorrelated across rows | **Residuals vs. Time** or **Durbin–Watson** ($\approx 2$) | Lag features, time-series modeling |
| **3. Normality of Errors** | $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ (vital for p-values) | **Q-Q Plot** bends sharply off 45° diagonal | `PowerTransformer` / `TransformedTargetRegressor` |
| **4. Homoscedasticity** | Constant error variance $\text{Var}(\epsilon^{(i)}) = \sigma^2$ | **Residuals vs. Fitted** forms a **funnel / megaphone** | Log-transform $y$ (`np.log1p`) |
| **5. Low Multicollinearity** | No exact/near linear redundancies among features | Correlation matrix or **VIF** $> 5\text{–}10$ | `drop="first"`, PCA, or **Ridge / Elastic Net** |

### Connection to Case Study 168 (`LogisticRegression`)
In [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb), our `LogisticRegression` base learner computes $z = \boldsymbol{\theta}^T \mathbf{x}$ and maps it through $\sigma(z) = (1 + e^{-z})^{-1}$. On the 1,000-row Case Study 168 dataset, standardizing inputs yields standardized log-odds weights `digit_count (+6.311)`, `special_char_count (+0.412)`, `domain_age_days (-3.511)`, and `url_length (-3.416)` (`intercept = -0.628`). Notice why `url_length` carries a negative conditional weight despite correlating positively overall with phishing: `url_length` is collinear with `digit_count` and `special_char_count`, so once digit/punctuation counts are fixed, extra alphabetic path length tilts toward legitimate deep-links—illustrating collinearity and why Case Study 168 embeds `StandardScaler` + $L_2$ regularization (`C=1.0`)!

---

## 9. High-Probability Viva Questions & Model Answers (10 Questions)

1. **Why is MSE convex for Linear Regression, and what does that guarantee?**
   - *Answer*: Its Hessian $\frac{2}{m}\mathbf{X}^T\mathbf{X}$ is positive semi-definite everywhere, forming a single bowl with **no local minima**. Gradient Descent is guaranteed to approach the global minimum if $\eta$ is small enough.
2. **If $n = 100{,}000$ features and $m = 50{,}000$ rows, why prefer `SGDRegressor` over `LinearRegression`?**
   - *Answer*: SVD (`LinearRegression`) costs $O(m \cdot n^2)$ which becomes prohibitively slow at $n = 100{,}000$, whereas SGD scales linearly in $n$ ($O(n)$ per step) and supports out-of-core batches.
3. **Why does Scikit-Learn's `LinearRegression` use SVD pseudoinverse ($\mathbf{X}^+\mathbf{y}$) instead of $(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$?**
   - *Answer*: $(\mathbf{X}^T\mathbf{X})^{-1}$ crashes whenever $\mathbf{X}^T\mathbf{X}$ is singular ($m < n$ or collinear columns) and squares the condition number. SVD pseudoinverse always exists, is numerically stable, runs in $O(m n^2)$, and returns the minimum-norm solution.
4. **If $m = 10{,}000{,}000$ rows and $n = 5$ features, which algorithm wins?**
   - *Answer*: If all 10M × 5 numbers (~400 MB) fit in RAM, **SVD (`LinearRegression`)** is $O(m \cdot n^2)$ with $n=5$ and needs zero learning-rate tuning. If data exceeds RAM, use **SGD / Mini-Batch GD** out-of-core.
5. **What happens if learning rate $\eta$ is too small vs. too large in Gradient Descent?**
   - *Answer*: Too small $\implies$ tiny steps, painfully slow convergence. Too large $\implies$ overshoots across the valley wall onto higher ground, bouncing outward and diverging to `NaN` / $\infty$.
6. **Prove why feature scaling dramatically accelerates Gradient Descent.**
   - *Answer*: Unscaled features stretch the MSE bowl into a narrow canyon (in Case Study 168, raw $\kappa = 1.94 \times 10^8$ drops to `122.23` after `StandardScaler`), causing gradients to bounce perpendicular to the valley rather than pointing toward the minimum.
7. **In SGD, why don't we divide the gradient by $m$, and why must rows be shuffled (IID)?**
   - *Answer*: Because each step estimates the gradient from $1$ sample (not $m$); dividing by $m$ would shrink updates nearly to zero. Shuffling ensures IID sampling so noisy gradients average toward the true global direction rather than oscillating between sorted classes.
8. **What is Simulated Annealing / a Learning Rate Schedule in SGD?**
   - *Answer*: A decaying schedule (e.g., `t0 / (t + t1)`) starts with large $\eta$ for fast exploration and gradually shrinks $\eta$ so parameters settle tightly around the minimum instead of bouncing forever.
9. **Distinguish `fit()`, `warm_start=True`, and `partial_fit()` in `SGDRegressor`.**
   - *Answer*: `fit()` resets weights and iteration counters. `warm_start=True` keeps weights across `fit()` calls while respecting `max_iter`/`tol`. `partial_fit()` executes one incremental pass preserving both weights and the learning schedule counter `t_`.
10. **What does a funnel shape in a Residuals vs. Fitted plot diagnose, and how do you fix it?**
    - *Answer*: **Heteroscedasticity** (non-constant error variance), fixed via log/power target transforms (`TransformedTargetRegressor` with `np.log1p`) or weighted least squares.
