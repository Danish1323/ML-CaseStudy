# Module VIII (Part 1): Dimensionality Reduction & Principal Component Analysis (PCA)

> **Syllabus Alignment**: *Module VIII — Dimensionality Reduction & Ensembles: Curse of Dimensionality, Projection vs. Manifold Learning, Principal Component Analysis (PCA), SVD, Variance Explained, Variants & Nonlinear Embeddings.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 7: Dimensionality Reduction** (pp. 221–243).  
> **Case Study Link**: *Case Study 168 — Voting Ensemble for Phishing URL Detection* (`url_length`, `digit_count`, `special_char_count`, `domain_age_days`).

---

## Learning Objectives (0-to-100 Roadmap)
By the end of this guide, you will be able to:
1. **Level 0 (Intuition)**: Explain why adding thousands of features often *hurts* ML models rather than helping, and visualize PCA as finding the "best camera angle."
2. **Level 50 (Mechanics & Math)**: Derive the exact hypercube edge-concentration probability $1 - (1 - 2\epsilon)^d$ and expected point distance $\sqrt{d/6}$, compute PCA both via Covariance Eigendecomposition and Singular Value Decomposition (SVD), and execute a full hand-calculated $2\text{D} \to 1\text{D}$ PCA projection + reconstruction.
3. **Level 100 (Engineering & Viva Defense)**: Choose between `PCA`, `RandomizedPCA`, `IncrementalPCA`, `KernelPCA`, `GaussianRandomProjection`, `LLE`, `t-SNE`, and `UMAP`; prevent scaling traps (`StandardScaler` before PCA); and defend why Case Study 168 intentionally avoids PCA in production.

---

## 1. Why Reduce Dimensions? (Benefits & Trade-offs)

Before diving into the mathematics, ask a practical engineering question: *If my dataset has 10,000 columns, shouldn't I keep all 10,000 so I don't throw away information?*

In practice, reducing $n$ features down to $d \ll n$ yields four major wins—alongside two real costs:

| Dimension | Gains from Dimensionality Reduction | Costs / Trade-offs to Watch For |
| :--- | :--- | :--- |
| **Speed & Compute** | Training time drops dramatically (often quadratically or cubically for SVD/KNN/SVM). | Adds a transformation step (`.transform()`) during inference. |
| **Memory & Storage** | Compresses giant matrices (e.g., MNIST $784 \to 154$ pixels preserves 95% variance at ~20% disk footprint). | Some information is permanently discarded (reconstruction error). |
| **Model Quality** | Eliminates redundant/correlated noise, fights overfitting, and cures distance collapse in KNN/K-Means. | **Destroys human interpretability**: raw features like `domain_age_days` turn into abstract axes `PC1, PC2`. |
| **Visualization** | Compresses $n\text{D}$ data to $2\text{D}$ or $3\text{D}$ so humans can inspect clusters, outliers, and class overlap visually. | 2D scatter plots can distort global distances (especially with t-SNE). |

> **Géron's Golden Rule (Ch. 7, p. 222)**: *Try training your ML system on the original raw features first before reaching for dimensionality reduction!* Only compress when training is too slow, memory overflows, distances collapse, or you need 2D/3D visualization.

---

## 2. The Curse of Dimensionality (Exact Geometry & Math!)

Humans live in 3 spatial dimensions, so our geometric intuition completely breaks down in 1,000D or 10,000D space.

### Phenomenon A: Almost Every Point Lives at the Edges (Exact Hypercube Proof!)
Consider a **$d$-dimensional unit hypercube** $[0, 1]^d$:
- For $d = 1$: a line segment $[0, 1]$ of length $1$.
- For $d = 2$: a unit square $[0, 1]^2$.
- For $d = 3$: a unit cube $[0, 1]^3$.
- For $d = 4$: a tesseract $[0, 1]^4$, and so on.

Suppose we sample a point $\mathbf{x} = (x_1, x_2, \dots, x_d)$ **uniformly at random** inside $[0, 1]^d$, where each coordinate $x_j \sim \text{Uniform}(0, 1)$ independently.  
When is $\mathbf{x}$ considered **within distance $\epsilon$ of ANY border** of the hypercube?
- Let $\epsilon = 0.001$.
- Along a single coordinate $j$, the point is strictly *away* from both borders (`0` and `1`) only if $x_j \in [\epsilon, 1 - \epsilon] = [0.001, 0.999]$.
- The width of this safe interior interval is $1 - 2\epsilon = 0.998$.
- For $\mathbf{x}$ to stay inside the safe interior across **ALL $d$ coordinates simultaneously**, every independent coordinate must land in $[0.001, 0.999]$:
  $$P(\text{strictly inside safe core}) = (1 - 2\epsilon)^d = (0.998)^d$$
- Therefore, by the complement rule, the probability that $\mathbf{x}$ lies **within $0.001$ of at least one border** is:
  $$P(\text{near a border}) = 1 - (1 - 2\epsilon)^d = 1 - (0.998)^d$$

Look at how violently this probability explodes as $d$ grows:

| Dimensions ($d$) | Interior Width $(1 - 2\epsilon)^d$ | $P(\text{within } 0.001 \text{ of a border})$ | Geometric Intuition |
| :---: | :---: | :---: | :--- |
| **$1\text{D}$ (Segment)** | $0.998^1 = 0.998000$ | **$0.20\%$** | Almost always safely in the middle |
| **$2\text{D}$ (Square)** | $0.998^2 = 0.996004$ | **$0.40\%$** ($\approx 0.4\%$) | 99.6% of area is in the safe center |
| **$3\text{D}$ (Cube)** | $0.998^3 = 0.994012$ | **$0.60\%$** | Still overwhelmingly interior |
| **$10\text{D}$** | $0.998^{10} \approx 0.980179$ | **$1.98\%$** | Slowly creeping outward |
| **$100\text{D}$** | $0.998^{100} \approx 0.818567$ | **$18.14\%$** | Nearly 1 in 5 points touches an edge |
| **$1{,}000\text{D}$** | $0.998^{1000} \approx 0.135065$ | **$86.49\%$** | Most points are extreme outliers! |
| **$10{,}000\text{D}$** | $0.998^{10000} \approx 2.04 \times 10^{-9}$ | **$99.9999998\%$** | **Literally every point sits on the skin!** |

**Why this breaks ML**: Almost every test instance you see in high dimensions lies near an unexplored edge/corner of the hypercube—meaning the model must **extrapolate** rather than interpolate!

---

### Phenomenon B: Space Becomes Unimaginably Sparse (Distance Explosion!)
Now pick **two random points** $\mathbf{X}, \mathbf{Y} \sim \text{Uniform}([0, 1]^d)$ independently. What is the expected Euclidean distance $\mathbb{E}[\|\mathbf{X} - \mathbf{Y}\|_2]$?

Let's derive the scaling cleanly from first principles:
1. For any single coordinate $j$, $X_j, Y_j \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, 1)$, so $\mathbb{E}[X_j] = \frac{1}{2}$ and $\text{Var}(X_j) = \frac{1}{12}$.
2. Because $X_j$ and $Y_j$ are independent with equal mean:
   $$\mathbb{E}[(X_j - Y_j)^2] = \text{Var}(X_j - Y_j) = \text{Var}(X_j) + \text{Var}(Y_j) = \frac{1}{12} + \frac{1}{12} = \frac{1}{6}$$
3. Summing squared coordinate differences across all $d$ independent axes:
   $$\mathbb{E}\left[\|\mathbf{X} - \mathbf{Y}\|_2^2\right] = \sum_{j=1}^d \mathbb{E}[(X_j - Y_j)^2] = \frac{d}{6}$$
4. For small $d$, exact integration gives $\mathbb{E}[\|\mathbf{X}-\mathbf{Y}\|_2] = \frac{1}{3} \approx 0.33$ (1D), $\approx 0.52$ (2D), and $\approx 0.66$ (3D). As $d$ grows large, by concentration of measure, $\|\mathbf{X} - \mathbf{Y}\|_2$ concentrates tightly around its root-mean-square:
   $$\mathbb{E}\left[\|\mathbf{X} - \mathbf{Y}\|_2\right] \approx \sqrt{\frac{d}{6}}$$

Look at what happens to nearest-neighbor distances:
- **1D**: Average gap $\approx 0.33$
- **2D**: Average gap $\approx 0.52$
- **3D**: Average gap $\approx 0.66$
- **100D**: $\sqrt{100 / 6} \approx \mathbf{4.08}$
- **10,000D**: $\sqrt{10{,}000 / 6} \approx \mathbf{40.82}$
- **1,000,000D**: $\sqrt{1{,}000{,}000 / 6} \approx \mathbf{408.25}$ (even though every single coordinate only goes from $0$ to $1$!)

**Consequence for KNN, K-Means & Overfitting**:
If you want points in 100D to sit within average spacing $0.1$ of each other—matching 10 points along a 1D line—you wouldn't need $10 \times 100 = 1{,}000$ samples; you would need $10^{100}$ samples (more atoms than exist in the observable universe!). Without exponentially more data, training instances sit like lonely islands in an empty ocean, causing **distance-based models (`KNeighborsClassifier`, `KMeans`, RBF `SVC`) to lose discriminative power** (all points become roughly equidistant!) and flexible models to overfit wildly.

---

### Why Doesn't All Real-World ML Die Immediately? (The Manifold Hypothesis)
Thankfully, real-world high-dimensional datasets are **NOT** uniformly spread across the entire hypercube! Two structural properties save us:
1. **Feature Correlation**: In a 28×28 MNIST digit image (`784` dimensions), border pixels are almost always white (`0`), and adjacent pixels move together smoothly.
2. **The Manifold Hypothesis**: Most real-world $n$-dimensional data actually lies on (or very close to) a much lower-dimensional **manifold** ($d \ll n$) twisted inside the $n$-dimensional ambient space.
   - *Formal definition*: A **$d$-dimensional manifold** is a part of an $n$-dimensional space ($d < n$) that locally resembles a flat $d$-dimensional Euclidean space (just as Earth is a curved 2D sphere surface in 3D space, yet your neighborhood map looks flat in 2D!).

---

## 3. Two Paradigms: Projection vs. Manifold Learning

How do we collapse $n$ dimensions down to $d$ dimensions while preserving structure?

### Approach 1: Projection (Linear Subspace Shadow)
Imagine points floating inside a 3D room, almost all lying close to a single flat tilted sheet of glass (a 2D hyperplane).
- **Projection** drops every 3D point perpendicularly onto that flat 2D sheet (like casting a crisp shadow onto a wall).
- **Algorithms**: **PCA**, **Random Projection**, **LDA**.
- **Strength**: Simple, fast, closed-form/linear, easy to apply to brand-new unseen test URLs (`X_test @ W_d`), and invertible (`X_recovered = Z @ W_d.T`).
- **Fatal Weakness**: Fails whenever the lower-dimensional sheet **twists or rolls up on itself**!

### Approach 2: Manifold Learning ("Unrolling" the Swiss Roll)
Consider Aurélien Géron's famous **Swiss Roll** (Ch. 7, pp. 224–226): a flat 2D colorful ribbon rolled up like a spiral pastry in 3D space.

```text
  Flat Linear Projection (PCA):             Manifold Learning (LLE / UMAP):
    3D Spiral  --->  Squashed 2D shadow!      3D Spiral  --->  Unrolled 2D strip!
    [Red/Yellow/Blue mashed together]         [Red] [Orange] [Yellow] [Green] [Blue]
```

- If you use **flat linear Projection (PCA)** on the Swiss Roll, it simply squashes the spiral layers flat on top of each other—red, yellow, green, and blue regions get mashed into an inseparable soup!
- **Manifold Learning** tries to *unwrap / unroll* the 2D spiral sheet while keeping nearby points on the sheet close together.
- **Algorithms**: **LLE (`LocallyLinearEmbedding`)**, **Isomap**, **t-SNE**, **UMAP**, **Kernel PCA** (via nonlinear feature mapping).

> **Subtle Exam Trap (Géron Ch. 7, Fig. 7-6, p. 226)**: *Is Manifold Learning ALWAYS better than Projection for downstream classification?*  
> **NO!** Sometimes a clean straight plane in 3D already slices the Swiss Roll classes apart cleanly (e.g., split by $x_1 > 6$), whereas unrolling the spiral can bend a simple boundary into a tangled zigzag! Always validate dimensionality reduction using your downstream supervised task's CV score!

---

## 4. Principal Component Analysis (PCA): From Camera Analogy to SVD

### Level 0 Analogy: The Best Camera Angle
Suppose you want to photograph a 3D airplane with a 2D camera while preserving as much visual separation and detail as possible:
- **Nose-on angle**: Wings, fuselage, and tail collapse into one tiny overlapping circle—almost zero spread (**low variance**, high information loss).
- **Diagonal side angle**: The airplane stretches cleanly across the frame along its longest axis—**maximum variance preserved**!

PCA automatically discovers the exact orthogonal camera axes ordered from **most spread** ($\text{PC}_1$) to **least spread** ($\text{PC}_n$).

---

### Two Equivalent Mathematical Formulations of PCA
Suppose data $\mathbf{X} \in \mathbb{R}^{m \times n}$ has already been **mean-centered** ($\bar{\mathbf{x}} = \mathbf{0}$). We want a unit direction vector $\mathbf{c}_1 \in \mathbb{R}^n$ ($\|\mathbf{c}_1\|_2 = 1$) to project each point onto ($z^{(i)} = \mathbf{c}_1^T \mathbf{x}^{(i)}$).

1. **Formulation A — Maximize Projected Variance**:
   $$\max_{\|\mathbf{c}_1\|=1} \; \frac{1}{m} \sum_{i=1}^{m} \left(\mathbf{c}_1^T \mathbf{x}^{(i)}\right)^2 = \mathbf{c}_1^T \mathbf{\Sigma} \mathbf{c}_1$$
2. **Formulation B — Minimize Mean Squared Reconstruction Error**:
   Each point's orthogonal reconstruction from 1D back to $n\text{D}$ is $\hat{\mathbf{x}}^{(i)} = (\mathbf{c}_1^T \mathbf{x}^{(i)})\mathbf{c}_1$. We want:
   $$\min_{\|\mathbf{c}_1\|=1} \; \frac{1}{m} \sum_{i=1}^{m} \left\|\mathbf{x}^{(i)} - \hat{\mathbf{x}}^{(i)}\right\|_2^2$$

**Why are both objectives 100% identical?**  
By the Pythagorean theorem for orthogonal projection onto $\mathbf{c}_1$:
$$\left\|\mathbf{x}^{(i)}\right\|_2^2 = \left\|\hat{\mathbf{x}}^{(i)}\right\|_2^2 + \left\|\mathbf{x}^{(i)} - \hat{\mathbf{x}}^{(i)}\right\|_2^2$$
Averaging over all $m$ samples:
$$\underbrace{\text{Total Variance}}_{\text{Constant!}} = \underbrace{\text{Projected Variance}}_{\text{Maximize!}} + \underbrace{\text{Reconstruction MSE}}_{\text{Minimize!}}$$
Maximizing the variance along the chosen axis **simultaneously minimizes** the squared distance lost between the original points and their projections!

---

### Method 1: Covariance Matrix & Eigendecomposition (Textbook Theory)
1. **Center** every feature (subtract column mean $\mu_j$): $\mathbf{X}_c = \mathbf{X} - \bar{\mathbf{x}}$.
2. **Compute the $n \times n$ sample covariance matrix**:
   $$\mathbf{S} = \frac{1}{m - 1} \mathbf{X}_c^T \mathbf{X}_c$$
3. **Solve the eigenvalue problem** $\mathbf{S}\mathbf{v}_k = \lambda_k \mathbf{v}_k$ (via Lagrange multipliers on $\mathbf{v}^T \mathbf{S} \mathbf{v} - \lambda(\mathbf{v}^T \mathbf{v} - 1)$):
   - Because $\mathbf{S}$ is symmetric and positive semidefinite, all eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n \ge 0$ are real and non-negative.
   - Their corresponding unit eigenvectors $\mathbf{c}_1, \mathbf{c}_2, \dots, \mathbf{c}_n$ are **mutually orthogonal** ($\mathbf{c}_i^T \mathbf{c}_j = 0$ for $i \ne j$).
4. **Build the projection matrix** $\mathbf{W}_d = [\mathbf{c}_1 \mid \mathbf{c}_2 \mid \dots \mid \mathbf{c}_d] \in \mathbb{R}^{n \times d}$ and project:
   $$\mathbf{X}_{d\text{-proj}} = \mathbf{X}_c \mathbf{W}_d \in \mathbb{R}^{m \times d}$$

### Method 2: Singular Value Decomposition / SVD (What Scikit-Learn Actually Runs!)
Computing $\mathbf{X}_c^T \mathbf{X}_c$ explicitly squares the condition number and is numerically less stable than running **SVD directly on $\mathbf{X}_c$** (Géron Ch. 7, Eq. 7-1, p. 228):
$$\mathbf{X}_c = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$$
- $\mathbf{U} \in \mathbb{R}^{m \times m}$ (or $m \times r$ thin): left singular vectors.
- $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$: diagonal matrix of singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$.
- $\mathbf{V} \in \mathbb{R}^{n \times n}$: columns of $\mathbf{V}$ are **literally the exact Principal Component unit vectors** $\mathbf{c}_1, \dots, \mathbf{c}_n$!
- **Exact algebraic bridge between SVD and Covariance Eigenvalues**:
  $$\mathbf{S} = \frac{1}{m-1} \mathbf{X}_c^T \mathbf{X}_c = \frac{1}{m-1} \mathbf{V} \boldsymbol{\Sigma}^T \mathbf{U}^T \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T = \mathbf{V} \left(\frac{\boldsymbol{\Sigma}^2}{m-1}\right) \mathbf{V}^T \implies \lambda_k = \frac{\sigma_k^2}{m - 1}$$
- **Projection & Reconstruction**:
  $$\mathbf{X}_{d\text{-proj}} = \mathbf{X}_c \mathbf{W}_d \qquad \text{and} \qquad \mathbf{X}_{\text{recovered}} = \mathbf{X}_{d\text{-proj}} \mathbf{W}_d^T + \bar{\mathbf{x}}$$
  *(Note: PCA axes have a **sign ambiguity**—flipping $\mathbf{c}_k \to -\mathbf{c}_k$ leaves variance and reconstruction identical; `sklearn` uses deterministic sign-flipping so `.fit()` is reproducible.)*

---

## 5. Complete Hand-Worked Numerical Example: 2D $\to$ 1D PCA

Let's walk through a complete $4$-point $2\text{D} \to 1\text{D}$ PCA calculation by hand (every number verified!) so you can solve any PCA exam question effortlessly.

Suppose we have $m = 4$ data points in $n = 2$ dimensions:
$$\mathbf{X} = \begin{bmatrix} 1 & 2 \\ 2 & 1 \\ 4 & 5 \\ 5 & 4 \end{bmatrix}$$

### Step 1: Compute Feature Means & Center the Data
- $\bar{x}_1 = \frac{1 + 2 + 4 + 5}{4} = 3.0$, $\quad \bar{x}_2 = \frac{2 + 1 + 5 + 4}{4} = 3.0$.
- Subtract $\bar{\mathbf{x}} = [3, 3]$ from every row:
  $$\mathbf{X}_c = \begin{bmatrix} -2 & -1 \\ -1 & -2 \\ +1 & +2 \\ +2 & +1 \end{bmatrix}$$

### Step 2: Compute the Sample Covariance Matrix $\mathbf{S}$
$$\mathbf{X}_c^T \mathbf{X}_c = \begin{bmatrix} (-2)^2 + (-1)^2 + 1^2 + 2^2 & (-2)(-1) + (-1)(-2) + (1)(2) + (2)(1) \\ (-2)(-1) + (-1)(-2) + (1)(2) + (2)(1) & (-1)^2 + (-2)^2 + 2^2 + 1^2 \end{bmatrix} = \begin{bmatrix} 10 & 8 \\ 8 & 10 \end{bmatrix}$$
Divide by $m - 1 = 3$:
$$\mathbf{S} = \frac{1}{3}\begin{bmatrix} 10 & 8 \\ 8 & 10 \end{bmatrix} = \begin{bmatrix} 10/3 & 8/3 \\ 8/3 & 10/3 \end{bmatrix}$$

### Step 3: Find Eigenvalues ($\lambda_1, \lambda_2$)
Solve $\det(\mathbf{S} - \lambda \mathbf{I}) = 0$:
$$\left(\frac{10}{3} - \lambda\right)^2 - \left(\frac{8}{3}\right)^2 = 0 \implies \frac{10}{3} - \lambda = \pm \frac{8}{3}$$
- **Largest eigenvalue**: $\lambda_1 = \frac{10}{3} + \frac{8}{3} = \frac{18}{3} = \mathbf{6.0}$
- **Smallest eigenvalue**: $\lambda_2 = \frac{10}{3} - \frac{8}{3} = \mathbf{\frac{2}{3}} \approx 0.6667$

Check **Explained Variance Ratio** (notice eigenvalues sum to trace $\frac{10}{3}+\frac{10}{3} = \frac{20}{3}$!):
- $\text{PC}_1$ captures: $\frac{\lambda_1}{\lambda_1 + \lambda_2} = \frac{6}{20/3} = \frac{18}{20} = \mathbf{90.0\%}$ of total variance!
- $\text{PC}_2$ captures: $\frac{2/3}{20/3} = \frac{2}{20} = \mathbf{10.0\%}$ of total variance!

### Step 4: Find Unit Eigenvectors ($\mathbf{c}_1, \mathbf{c}_2$)
For $\lambda_1 = 6$:
$$(\mathbf{S} - 6\mathbf{I})\mathbf{v}_1 = \begin{bmatrix} -8/3 & 8/3 \\ 8/3 & -8/3 \end{bmatrix} \begin{bmatrix} v_{11} \\ v_{12} \end{bmatrix} = \mathbf{0} \implies v_{11} = v_{12}$$
Normalize to unit length ($\|\mathbf{c}_1\|_2 = 1$):
$$\mathbf{c}_1 = \begin{bmatrix} \frac{1}{\sqrt{2}} \\ \frac{1}{\sqrt{2}} \end{bmatrix} \approx \begin{bmatrix} 0.7071 \\ 0.7071 \end{bmatrix}, \qquad \mathbf{c}_2 = \begin{bmatrix} -\frac{1}{\sqrt{2}} \\ \frac{1}{\sqrt{2}} \end{bmatrix} \approx \begin{bmatrix} -0.7071 \\ 0.7071 \end{bmatrix}$$
*(Notice $\mathbf{c}_1^T \mathbf{c}_2 = 0$ — strictly perpendicular! And via SVD, the singular values of $\mathbf{X}_c$ are $\sigma_1 = \sqrt{3 \cdot 6} = \sqrt{18} \approx 4.2426$ and $\sigma_2 = \sqrt{3 \cdot \frac{2}{3}} = \sqrt{2} \approx 1.4142$!)*

### Step 5: Project $2\text{D} \to 1\text{D}$ ($\mathbf{W}_1 = [\mathbf{c}_1]$)
$$\mathbf{Z} = \mathbf{X}_c \mathbf{c}_1 = \begin{bmatrix} -2 & -1 \\ -1 & -2 \\ 1 & 2 \\ 2 & 1 \end{bmatrix} \begin{bmatrix} 1/\sqrt{2} \\ 1/\sqrt{2} \end{bmatrix} = \begin{bmatrix} -3/\sqrt{2} \\ -3/\sqrt{2} \\ +3/\sqrt{2} \\ +3/\sqrt{2} \end{bmatrix} \approx \begin{bmatrix} -2.1213 \\ -2.1213 \\ +2.1213 \\ +2.1213 \end{bmatrix}$$
Four 2D points have been compressed to four single numbers!

### Step 6: Reconstruct $1\text{D} \to 2\text{D}$ & Verify Reconstruction Error
$$\hat{\mathbf{X}} = \mathbf{Z}\mathbf{c}_1^T + \bar{\mathbf{x}} = \begin{bmatrix} -1.5 & -1.5 \\ -1.5 & -1.5 \\ +1.5 & +1.5 \\ +1.5 & +1.5 \end{bmatrix} + \begin{bmatrix} 3 & 3 \\ 3 & 3 \\ 3 & 3 \\ 3 & 3 \end{bmatrix} = \begin{bmatrix} 1.5 & 1.5 \\ 1.5 & 1.5 \\ 4.5 & 4.5 \\ 4.5 & 4.5 \end{bmatrix}$$
Every reconstructed point has squared error $\|\mathbf{x}^{(i)} - \hat{\mathbf{x}}^{(i)}\|^2 = (-0.5)^2 + (0.5)^2 = 0.5$.
- **Mean Squared Reconstruction Error** = $\mathbf{0.500}$!
- Notice that the *population* variance along the dropped axis $\text{PC}_2$ is $\frac{m-1}{m}\lambda_2 = \frac{3}{4} \cdot \frac{2}{3} = \mathbf{0.500}$ — an exact identity!

---

## 6. Choosing the Number of Dimensions ($d$), Scree Plots & Compression

How many Principal Components should you keep? Never pick `d` blindly!

1. **Explained Variance Ratio (`pca.explained_variance_ratio_`)**:
   - Returns an array $[r_1, r_2, \dots, r_n]$ where $r_k = \frac{\lambda_k}{\sum_{j=1}^n \lambda_j}$ and $\sum r_k = 1.0$.
2. **Preserve a Variance Budget (`n_components=0.95`)**:
   - Passing a float in `(0.0, 1.0)` tells Scikit-Learn to keep the **smallest integer $d$** whose cumulative explained variance reaches at least that threshold (usually **95%** for downstream ML, **99%** for lossless-feeling compression).
   - *Classic Géron Example*: On MNIST (`784` pixel dimensions), keeping `95%` variance cuts dimensionality down to just **`154` dimensions**—an **~80% compression** with digits remaining completely legible after `.inverse_transform()`!
3. **Elbow Method / Scree Plot**:
   - Plot `np.cumsum(pca.explained_variance_ratio_)` vs. number of components $d$; look for the "elbow" where adding extra components stops adding meaningful variance.
4. **Task-Driven Hyperparameter Search**:
   - When feeding PCA into a supervised pipeline (`make_pipeline(StandardScaler(), PCA(), LogisticRegression())`), tune `pca__n_components` directly inside `RandomizedSearchCV` / `GridSearchCV` to maximize CV F1 or accuracy!

```python
import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Compression & Reconstruction (e.g., MNIST 784 -> ~154 dims -> 784)
pca = PCA(n_components=0.95, random_state=42)
X_reduced = pca.fit_transform(X_train_scaled)
X_recovered = pca.inverse_transform(X_reduced)  # Slight loss = dropped 5% variance
recon_mse = np.mean((X_train_scaled - X_recovered) ** 2)

# 2. Tuning KernelPCA + Downstream Classifier via GridSearchCV
clf = Pipeline([
    ("scaler", StandardScaler()),
    ("kpca", KernelPCA(n_components=2)),
    ("log_reg", LogisticRegression(max_iter=1000)),
])
param_grid = {
    "kpca__gamma": np.linspace(0.03, 0.05, 3),
    "kpca__kernel": ["rbf", "sigmoid"],
}
grid_search = GridSearchCV(clf, param_grid, cv=3, scoring="f1")
```

---

## 7. PCA Variants & Nonlinear Dimensionality Reduction Zoo

When standard `PCA()` is too slow, exceeds RAM, or fails on curved manifolds like the Swiss Roll, know which tool to pull out:

### A. Fast & Large-Scale Linear Variants
1. **Randomized PCA (`PCA(n_components=d, svd_solver="randomized")`)**:
   - *Why*: Exact SVD computes all $n$ components in $O(m \cdot n^2) + O(n^3)$. When $d \ll n$ and $m$ or $n$ is huge, Halko et al.'s stochastic algorithm quickly approximates the top $d$ components in **$O(m \cdot d^2) + O(d^3)$**—dramatically faster!
   - *Scikit-Learn default (`svd_solver="auto"`)*: Automatically switches to `"randomized"` if $\max(m, n) > 500$ and $d < 0.8 \min(m, n)$.
2. **Incremental PCA (`IncrementalPCA`)**:
   - *Problem*: Standard PCA requires loading the entire matrix $\mathbf{X}$ into RAM at once.
   - *Solution*: Splits training data into mini-batches (`n_batches = 100`) and updates components incrementally via `.partial_fit(X_batch)`, or streams straight from disk via `np.memmap` (`batch_size=...`).
3. **Random Projection (`GaussianRandomProjection`, `SparseRandomProjection`)**:
   - *Surprise Theorem (Johnson–Lindenstrauss Lemma)*: Multiplying $\mathbf{X}$ by a random matrix $\mathbf{P} \in \mathbb{R}^{d \times n}$ preserves pairwise distances within tolerance $\epsilon$ as long as:
     $$d \ge \frac{4 \ln(m)}{\frac{\epsilon^2}{2} - \frac{\epsilon^3}{3}}$$
   - **Shocking fact**: $d$ depends ONLY on the number of rows $m$ and tolerance $\epsilon$—**completely independent of the original feature count $n$!** (Check via `johnson_lindenstrauss_min_dim(m=5000, eps=0.1)` -> `d = 7,300`; great when $n = 1{,}000{,}000$!).

---

### B. Nonlinear & Manifold Learning Methods
1. **Kernel PCA (`KernelPCA`)**:
   - Applies the **Kernel Trick** (`kernel="rbf"`, `"poly"`, `"sigmoid"`)—implicitly projecting data into an infinite/high-dimensional reproducing kernel Hilbert space where curved structures (like the Swiss Roll or concentric rings) become linearly separable, then runs PCA there!
   - *Catch*: Cannot directly invert back to original space unless `fit_inverse_transform=True` (learns a ridge regression pre-image map), and scales poorly with $m$ ($O(m^2)$ to $O(m^3)$ Gram matrix). Since `KernelPCA` is unsupervised, tune `kernel` and `gamma` using `GridSearchCV` inside a pipeline with a downstream classifier!
2. **Locally Linear Embedding (`LocallyLinearEmbedding`, LLE)**:
   - Does **not** rely on projections! Two clean optimization steps (Géron Ch. 7, pp. 239–241):
     - **Step 1**: For each instance $\mathbf{x}^{(i)}$, find its $k$ closest neighbors and solve for weights $w_{i,j}$ that linearly reconstruct $\mathbf{x}^{(i)} \approx \sum_{j} w_{i,j} \mathbf{x}^{(j)}$ (subject to $\sum_j w_{i,j} = 1$, $w_{i,j}=0$ for non-neighbors).
     - **Step 2**: Freeze those learned weights $\hat{\mathbf{W}}$ and search for low-dimensional coordinates $\mathbf{z}^{(i)} \in \mathbb{R}^d$ that preserve those exact same local neighbor reconstructions: $\min_{\mathbf{Z}} \sum_i \|\mathbf{z}^{(i)} - \sum_j \hat{w}_{i,j} \mathbf{z}^{(j)}\|_2^2$.
   - *Pros/Cons*: Unrolls twisted manifolds cleanly locally, **but** distorts large-scale global distances and has **$O(d \cdot m^2)$** complexity in Step 2 (making it unusable for very large $m$).
3. **t-SNE (`TSNE`) vs. UMAP (`umap-learn`)**:
   - **t-SNE**: Models pairwise similarities in high-$D$ using Gaussians and in $2\text{D}/3\text{D}$ using heavy-tailed Student-$t$ distributions (avoiding the "crowding problem"), minimizing KL divergence. Unmatched for visually separating tight clusters (e.g., MNIST digits), **but**:
     - Very slow on huge datasets ($O(m^2)$ exact or $O(m \log m)$ Barnes-Hut).
     - **Non-parametric**: `TSNE` has **no `.transform()` method**! You cannot project brand-new unseen test points into an existing t-SNE plot.
     - Global cluster sizes and inter-cluster gaps mean **nothing** (hyperparameter `perplexity` changes layout).
   - **UMAP (Uniform Manifold Approximation and Projection)**: Builds a fuzzy topological manifold graph using Riemannian geometry/algebraic topology. Faster than t-SNE on large datasets, preserves **both local neighborhoods AND much more global structure**, AND supports `.transform()` on new test points!

### Master Comparison Table (Exam Cheat Sheet!)

| Method | Linear? | Supervised? | Supports `.transform()` on New Data? | Best Use Case | Key Bottleneck / Trap |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`PCA`** | Yes | No | Yes | General compression, noise removal, decorrelation | Must scale features first; fails on curved manifolds |
| **`IncrementalPCA`** | Yes | No | Yes | Huge $m$ that cannot fit in RAM | Mini-batch variance slightly approximates full SVD |
| **`GaussianRandomProjection`** | Yes | No | Yes | Ultra-high $n$ (e.g., 100k+ text/sparse cols) | Needs large $m$ or high $d$ to keep $\epsilon$ small |
| **`KernelPCA`** | No | No | Yes | Curved manifolds, nonlinear preprocessing | $O(m^2\text{–}m^3)$ memory/compute; hard to tune without labels |
| **`LLE`** | No | No | Yes | Unrolling thin manifolds like Swiss Roll | $O(dm^2)$ scaling; distorts global distances |
| **`LDA` (`LinearDiscriminantAnalysis`)** | Yes | **Yes** | Yes | Finding axes maximizing *class* separation (max $C-1$ dims) | Needs labels $y$; assumes Gaussian equal-covariance classes |
| **`t-SNE`** | No | No | **No** (`.fit_transform` only) | 2D cluster visualization (embeddings, MNIST) | Global distances meaningless; no new-point projection |
| **`UMAP`** | No | No | Yes | Fast 2D/3D visualization + manifold embedding | Requires separate `umap-learn` package; stochastic |

---

## 8. Connection to Case Study 168: Phishing URL Detection (Real Numbers!)

Let's test what actually happens if we run PCA on Case Study 168's `800` training URLs (`X_train`) across our 4 features: `url_length`, `digit_count`, `special_char_count`, `domain_age_days`!

### Trap #1: Running PCA WITHOUT `StandardScaler`
Look at the training standard deviations of our 4 features in `data/phishing_urls.csv`:
- `url_length`: $\sigma \approx 27.09$
- `digit_count`: $\sigma \approx 6.49$
- `special_char_count`: $\sigma \approx 4.74$
- `domain_age_days`: $\sigma \approx \mathbf{2{,}948.74}$!

Because `domain_age_days` varies in the thousands while `special_char_count` varies by ~5, running **unscaled `PCA()`** gives:
- `explained_variance_ratio_ = [0.999919, 0.000079, 0.000002, 0.000000]`!
**99.9919%** of unscaled variance is hijacked by `domain_age_days` alone—PCA becomes completely blind to URL length, digits, and special characters!

### With `StandardScaler` Inside a Pipeline (The Right Way!)
Once standardized ($\mu=0, \sigma=1$ per feature) on `X_train`:
- **PC1 (`72.99%` variance)**: Loadings `[+0.5422, +0.5226, +0.5619, -0.3423]` — captures the overall "Phishing Risk Axis" (longer URLs + more digits + more special chars + younger domains!).
- **PC2 (`19.36%` variance)**: Loadings `[+0.3300, -0.0079, +0.2444, +0.9118]` — separates legitimate long deep-linked banking URLs on old established domains from short/young links!
- **PC3 (`7.06%` variance)**: Loadings `[-0.4087, +0.8467, -0.2567, +0.2240]` — highlights digit-heavy patterns like raw IPv4 phishing URLs!
- **PC4 (`0.60%` variance)**: Noise/residual correlation between length and special characters (**cumulative first 3 PCs = `99.40%`**!).

### Code Demo: Exploring Case Study 168 with Scaled PCA (Diagnostic Only!)

```python
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/phishing_urls.csv")
feature_cols = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X_train, X_test, y_train, y_test = train_test_split(
    df[feature_cols], df["is_phishing"], test_size=0.20, stratify=df["is_phishing"], random_state=42
)

# Always scale inside a Pipeline fitted strictly on X_train!
pca_pipe = make_pipeline(StandardScaler(), PCA(n_components=0.95))
X_train_reduced = pca_pipe.fit_transform(X_train)

pca_step = pca_pipe.named_steps["pca"]
print("Components kept for >=95% variance:", pca_step.n_components_)  # 3
print("Explained variance ratios:", pca_step.explained_variance_ratio_.round(4))
```

### Why We Do NOT Put PCA Into Case Study 168's Production Ensemble
1. **No Curse of Dimensionality**: With $n = 4$ features and $m = 800$ training URLs ($200$ rows per feature!), we are nowhere near sparse high-dimensional space.
2. **Interpretability for Bank SOC Analysts**: Analysts need to explain *why* a URL was flagged (`domain_age_days = 12`, `special_char_count = 15`). Replacing them with `PC1 = +2.31` hides human reasoning.
3. **Tree Axis Alignment**: Decision Trees split cleanly along single raw thresholds (`domain_age_days <= 215`); rotating coordinates diagonally via PCA can actually force a shallow `max_depth=4` tree into awkward staircase splits!

---

## 9. Module VIII (Part 1) Examiner Viva Questions & Model Answers

1. **Q: Why does a random point in a 10,000-dimensional unit hypercube almost certainly sit near an edge?**  
   *A*: Staying more than $\epsilon=0.001$ away from all borders requires every independent coordinate to fall inside $[0.001, 0.999]$, which happens with probability $0.998^{10000} \approx 2.04 \times 10^{-9}$. Hence $1 - 0.998^{10000} \approx 99.9999998\%$ of points lie near at least one border.
2. **Q: Why do distance-based models like KNN degrade in high dimensions?**  
   *A*: Because the expected pairwise distance between uniform points scales as $\sqrt{d/6}$ and concentrates tightly around its mean—all points look roughly equally far apart, and training examples become exponentially sparse unless sample size grows exponentially with $d$.
3. **Q: Does PCA maximize variance or minimize reconstruction error?**  
   *A*: **Both simultaneously!** By the Pythagorean theorem for orthogonal projections, $\text{Total Variance} = \text{Projected Variance} + \text{Reconstruction MSE}$, so maximizing projected variance automatically minimizes squared projection error.
4. **Q: Why does Scikit-Learn compute PCA via SVD instead of forming $\mathbf{X}^T\mathbf{X}$?**  
   *A*: Computing $\mathbf{X}_c^T\mathbf{X}_c$ squares the matrix condition number and costs $O(mn^2)$ memory/precision loss, whereas thin SVD (`scipy.linalg` / LAPACK) extracts exact principal axes $\mathbf{V}$ directly from $\mathbf{X}_c = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ with superior numerical stability.
5. **Q: Must you scale features before running PCA?**  
   *A*: Yes, whenever features have different units or magnitudes! Without `StandardScaler`, Case Study 168's `domain_age_days` ($\sigma \approx 2949$) captures `99.99%` of unscaled variance and crushes `special_char_count` ($\sigma \approx 4.74$) to near zero.
6. **Q: Does PCA guarantee features become statistically independent?**  
   *A*: No! PCA makes principal components **linearly uncorrelated** ($\text{Cov}(\text{PC}_i, \text{PC}_j) = 0$), which only implies full independence if the data follows a multivariate Gaussian distribution. Non-linear dependencies (e.g., $y = x^2$) remain coupled.
7. **Q: When would you choose `IncrementalPCA` over standard `PCA`?**  
   *A*: When the training matrix does not fit in memory—`IncrementalPCA` processes mini-batches via `.partial_fit()` or `np.memmap`.
8. **Q: Why can't you use `TSNE` to preprocess training features before a classifier on test data?**  
   *A*: Standard `TSNE` learns a non-parametric embedding only for the fixed points passed to `.fit_transform()`; it has no `.transform()` method for projecting unseen test instances (unlike `PCA`, `KernelPCA`, or `UMAP`).
9. **Q: What is the difference between PCA and LDA (`LinearDiscriminantAnalysis`)?**  
   *A*: PCA is **unsupervised** (maximizes total feature variance ignoring labels $y$); LDA is **supervised** (finds at most $C-1$ linear axes that maximize the ratio of between-class separation to within-class scatter).
10. **Q: Should you apply PCA before saving Case Study 168's `VotingClassifier`?**  
    *A*: No! With only 4 dense, interpretable features and 1,000 rows, PCA offers no speed/curse-of-dimensionality benefit, harms security explainability, and rotates axis-aligned splits away from natural Decision Tree thresholds.
