# Module VII (Part 2): Hierarchical Clustering, DBSCAN & Gaussian Mixture Models

> **Syllabus Alignment**: *Module VII — Unsupervised Learning: Hierarchical Clustering (+ Density-Based DBSCAN/HDBSCAN & Probabilistic Gaussian Mixture Models).*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (O'Reilly, 2025), **Chapter 8: Unsupervised Learning Techniques** (DBSCAN & HDBSCAN, pp. 265–267; Agglomerative & Other Clustering Algorithms, pp. 267–269; Gaussian Mixtures, EM, Anomaly Detection, BIC/AIC & Bayesian GMM, pp. 269–279).  
> **Case Study 168 Connection**: Beyond rigid K-Means circles, **Agglomerative Clustering** builds an analyst-friendly taxonomy tree (*Dendrogram*) of phishing campaigns, **DBSCAN** automatically flags isolated zero-day outlier URLs (`label = -1`) without specifying $k$, and **Gaussian Mixture Models (GMMs)** assign soft probabilistic cluster memberships plus log-density **anomaly scores** for suspicious URLs!

---

## 0. The Big Picture: Going Beyond Rigid K-Means Circles

In Part 1, we saw K-Means' biggest blind spots:
1. You must guess $k$ upfront.
2. It forces clusters into rigid, equal-sized spheres (Voronoi cells).
3. It never marks outliers as "noise"—every extreme outlier is forced into some cluster!

Module VII Part 2 introduces **three distinct paradigms** that shatter those limits:

| Paradigm | Representative Algorithm | Needs $k$ Upfront? | Arbitrary Shapes? | Handles Outliers? | Native `.predict(X_new)`? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hierarchical** | `AgglomerativeClustering` | **No** (cut Dendrogram at any $k$!) | Yes (with Single/connectivity) | Sensitive (complete/Ward) | **No** (`.fit_predict()` only!) |
| **Density-Based** | `DBSCAN` / `HDBSCAN` | **No** (finds $k$ automatically!) | **Yes!** (moons, rings, snakes) | **Yes (`label = -1`!)** | **No** (pair with KNN on cores!) |
| **Probabilistic** | `GaussianMixture` (GMM) | Yes (pick via **BIC / AIC**) | **Elliptical / tilted** ($\boldsymbol{\Sigma}_k$) | **Yes** (`score_samples` density!) | **Yes!** (`predict` & `predict_proba`) |

---

## 1. Hierarchical Clustering: Trees of Clusters

### 1.1 Analogy: "Tiny Bubbles Floating on Water" (Géron, Ch. 8, p. 267)

Imagine watching tiny soap bubbles drifting on still water:
1. At $t = 0$, every data point is its own singleton bubble ($m$ bubbles).
2. Two closest bubbles drift together and fuse into a pair.
3. Pairs fuse into medium clusters, which fuse into giant bubbles, until **all points belong to one giant root bubble**!
4. If you record *every single merge* and *the height (distance) at which it happened*, you get an inverted tree diagram called a **Dendrogram**.

### 1.2 Agglomerative (Bottom-Up) vs. Divisive (Top-Down)
- **Agglomerative Clustering (`AgglomerativeClustering`)** — Bottom-up: Starts with $m$ singletons and merges the two closest clusters $m-1$ times until 1 cluster remains. (Used in 99% of practical tabular hierarchical tasks!)
- **Divisive Clustering (DIANA)** — Top-down: Starts with 1 giant cluster containing everything and recursively splits it until $m$ singletons remain. (Requires choosing optimal 2-way partitions at every step—computationally heavier!)

---

### 1.3 Linkage Criteria: Measuring Cluster-to-Cluster Distance (Top Examiner Favorite!)

Once clusters contain multiple points, how do you measure the distance $D(A, B)$ between **Cluster $A$** and **Cluster $B$**? There are four classic **Linkage Criteria**:

1. **Single Linkage (`linkage="single"`, Nearest-Neighbor)**:
   $$D_{\text{single}}(A, B) = \min_{a \in A,\, b \in B} d(a, b)$$
   - *Pros*: Can trace elongated, curved, non-spherical shapes!
   - *Fatal Flaw — **The Chaining Effect***: If two completely distinct clusters happen to have 1–2 noisy bridge points sitting between them, Single Linkage gleefully chains them together into one giant snake!

2. **Complete Linkage (`linkage="complete"`, Farthest-Neighbor)**:
   $$D_{\text{complete}}(A, B) = \max_{a \in A,\, b \in B} d(a, b)$$
   - *Pros*: Completely immune to chaining; produces tight, compact, roughly equal-diameter clusters!
   - *Cons*: Sensitive to single extreme outliers inside a cluster (one distant point inflates `max` distance).

3. **Average Linkage (`linkage="average"`, UPGMA)**:
   $$D_{\text{avg}}(A, B) = \frac{1}{|A| \cdot |B|} \sum_{a \in A} \sum_{b \in B} d(a, b)$$
   - Balanced compromise between Single's chaining and Complete's outlier sensitivity.

4. **Ward's Linkage (`linkage="ward"`, Scikit-Learn Default!)**:
   Instead of raw point-to-point distance, Ward merges the pair $(A, B)$ causing the **minimum increase in total Within-Cluster Sum of Squares (Inertia / SSE)**:
   $$\Delta \text{SSE}(A, B) = \text{SSE}(A \cup B) - \text{SSE}(A) - \text{SSE}(B) = \frac{|A| \cdot |B|}{|A| + |B|} \left\| \boldsymbol{\mu}_A - \boldsymbol{\mu}_B \right\|_2^2$$
   *(Note: `scipy.cluster.hierarchy.linkage(..., method="ward")` reports merge height as $d_{\text{Ward}}(A, B) = \sqrt{2 \cdot \Delta \text{SSE}(A, B)} = \sqrt{\frac{2|A||B|}{|A|+|B|}} \|\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\|_2$, which equals exact Euclidean distance when $|A|=|B|=1$!)*
   - *Pros*: Produces remarkably balanced, clean, low-variance clusters (best default for continuous tabular data!). Only works with Euclidean geometry.

---

### 1.4 Step-by-Step Hand-Worked Numerical Example A: Single vs. Complete vs. Average vs. Ward Linkage!

Consider **4 points** in 2D space designed to expose the **Chaining Effect**:
- $A = (0.0,\; 0.0)$
- $B = (1.6,\; 0.0)$
- $C = (3.6,\; 0.0)$ *(Bridge/extension horizontally along $x$-axis!)*
- $D = (0.0,\; 2.5)$ *(Compact neighbor vertically above $A$!)*

#### Step 0: Compute the Initial $4 \times 4$ Pairwise Euclidean Distance Matrix
- $d(A, B) = 1.6000$
- $d(A, C) = 3.6000$
- $d(A, D) = 2.5000$
- $d(B, C) = 3.6 - 1.6 = 2.0000$
- $d(B, D) = \sqrt{(1.6 - 0)^2 + (0 - 2.5)^2} = \sqrt{2.56 + 6.25} = \sqrt{8.81} = \mathbf{2.9682}$
- $d(C, D) = \sqrt{(3.6 - 0)^2 + (0 - 2.5)^2} = \sqrt{12.96 + 6.25} = \sqrt{19.21} = \mathbf{4.3829}$

| | $A$ | $B$ | $C$ | $D$ |
| :-: | :-: | :-: | :-: | :-: |
| **$A$** | `0` | **`1.6000`** | `3.6000` | `2.5000` |
| **$B$** | `1.6000` | `0` | `2.0000` | `2.9682` |
| **$C$** | `3.6000` | `2.0000` | `0` | `4.3829` |
| **$D$** | `2.5000` | `2.9682` | `4.3829` | `0` |

#### Step 1 (Identical for ALL 4 Linkages):
The globally smallest entry is $d(A, B) = \mathbf{1.6000}$ $\implies$ Merge **$A$ and $B$ into $\{A, B\}$** at height **`1.6000`**!

Now we have 3 remaining clusters: **`{A, B}`**, **`{C}`**, and **`{D}`**. Notice how the 4 linkages **diverge at Step 2**!

#### Step 2 Under Single Linkage (`min` distance — Chaining in Action!)
- $D_{\text{single}}(\{A,B\}, C) = \min\bigl(d(A,C), d(B,C)\bigr) = \min(3.6000,\; 2.0000) = \mathbf{2.0000}$
- $D_{\text{single}}(\{A,B\}, D) = \min\bigl(d(A,D), d(B,D)\bigr) = \min(2.5000,\; 2.9682) = \mathbf{2.5000}$
- $D_{\text{single}}(C, D) = 4.3829$
- **Winner**: Merge **`{A, B}` with `C`** at height **`2.0000`** $\implies$ forms horizontal chain **`{A, B, C}`**!
- **Step 3**: Merge `{A, B, C}` with `D` at $\min(2.5000, 2.9682, 4.3829) = \mathbf{2.5000}$.

#### Step 2 Under Complete Linkage (`max` distance — Resisting Chaining!)
- $D_{\text{complete}}(\{A,B\}, C) = \max(3.6000,\; 2.0000) = \mathbf{3.6000}$
- $D_{\text{complete}}(\{A,B\}, D) = \max(2.5000,\; 2.9682) = \mathbf{2.9682}$
- $D_{\text{complete}}(C, D) = 4.3829$
- **Winner**: Merge **`{A, B}` with `D`** at height **`2.9682`** $\implies$ forms compact cluster **`{A, B, D}`**, rejecting the chain to $C$!
- **Step 3**: Merge `{A, B, D}` with `C` at $\max(3.6000, 2.0000, 4.3829) = \mathbf{4.3829}$.

#### Step 2 Under Average Linkage (UPGMA)
- $D_{\text{avg}}(\{A,B\}, C) = \frac{3.6000 + 2.0000}{2} = \mathbf{2.8000}$
- $D_{\text{avg}}(\{A,B\}, D) = \frac{2.5000 + 2.9682}{2} = \mathbf{2.7341}$
- **Winner**: Merge **`{A, B}` with `D`** at height **`2.7341`**!
- **Step 3**: Merge `{A, B, D}` with `C` at $\frac{3.6000 + 2.0000 + 4.3829}{3} = \mathbf{3.3276}$.

#### Step 2 Under Ward's Linkage (Minimum Variance Increase!)
Centroid of $\{A, B\}$ is $\boldsymbol{\mu}_{AB} = (0.8,\; 0.0)$ ($n_{AB} = 2$):
- Compare merging $\{A, B\}$ with $C(3.6, 0.0)$ ($n_C = 1$):
  $$\|\boldsymbol{\mu}_{AB} - C\|^2 = (3.6 - 0.8)^2 + 0^2 = 7.84 \implies d_{\text{Ward}} = \sqrt{\frac{2(2)(1)}{2+1} \times 7.84} = \sqrt{10.4533} = \mathbf{3.2332}$$
- Compare merging $\{A, B\}$ with $D(0.0, 2.5)$ ($n_D = 1$):
  $$\|\boldsymbol{\mu}_{AB} - D\|^2 = (0 - 0.8)^2 + (2.5 - 0)^2 = 0.64 + 6.25 = 6.89 \implies d_{\text{Ward}} = \sqrt{\frac{2(2)(1)}{2+1} \times 6.89} = \sqrt{9.1867} = \mathbf{3.0310}$$
- **Winner**: Merge **`{A, B}` with `D`** at height **`3.0310`**!
- **Step 3**: Merge `{A, B, D}` (centroid `(0.5333, 0.8333)`, $n=3$) with `C(3.6, 0)` ($n=1$):
  $$d_{\text{Ward}} = \sqrt{\frac{2(3)(1)}{3+1}\bigl((3.6-0.5333)^2 + (-0.8333)^2\bigr)} = \sqrt{1.5 \times (9.4044 + 0.6944)} = \mathbf{3.8921}$$

### 1.5 Reading & Cutting a Dendrogram
Look at the resulting merge heights for **Complete Linkage** vs **Single Linkage**:
```text
Complete Linkage Dendrogram:                Single Linkage Dendrogram (Chaining!):
  Height                                      Height
   4.38 +---------------+                      2.50 +---------------+
        |               |                           |               |
   2.97 +-------+       |                      2.00 +-------+       |
   (Cut)|-------|- - - -|- - (k=2!)                 |       |       |
   1.60 +---+   |       |                      1.60 +---+   |       |
        |   |   |       |                           |   |   |       |
        A   B   D       C                           A   B   C       D
```
- Draw a horizontal slice across the **longest vertical uninterrupted gap** (in Complete Linkage, between `2.97` and `4.38`, say at `height = 3.5`): your horizontal line slices **2 vertical stems** (`{A, B, D}` and `{C}`) $\implies$ optimal $k = 2$! Notice how Single Linkage chained `C` onto `{A, B}` early at `2.00`, leaving `D` isolated!
- **Scaling Trick in Géron (Ch. 8, p. 267)**: Vanilla Agglomerative Clustering is $O(m^3)$ (or $O(m^2 \log m)$) in memory/time! You can make it scale gracefully to large datasets by passing a sparse **`connectivity` matrix** (e.g., `kneighbors_graph(X, n_neighbors=10)`), restricting merges only to local neighbors!

---

## 2. Density-Based Clustering: DBSCAN & HDBSCAN

What if clusters form **two interlocking crescent moons** with scattered outlier points? K-Means and Ward's Hierarchical fail completely—**DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** nails it effortlessly! (Géron, Ch. 8, pp. 265–267.)

### 2.1 The "Crowded City Plazas" Analogy & Core/Border/Noise Definitions
Imagine walking through a dark city carrying a circular **flashlight of radius $\varepsilon$ (`eps`)**. At every person you visit, count how many people stand inside the light beam (**including that person**), comparing against threshold **`min_samples`**:
1. **Core Instance**: Has **$\ge$ `min_samples`** points inside its $\varepsilon$-neighborhood! (Stands inside a dense plaza!)
2. **Border Instance**: Has **$< \text{min\_samples}$** points inside its own $\varepsilon$-circle, *but* falls inside the $\varepsilon$-circle of at least one Core Instance! (Stands on the quiet sidewalk right next to the plaza!)
3. **Noise / Anomaly (`label = -1`)**: Neither a Core Instance nor within $\varepsilon$ of any Core Instance! (Isolated stranger in an empty alley!)

#### How DBSCAN Forms Clusters:
Pick an unvisited Core Instance and expand outward recursively: **every Core Instance reachable through overlapping $\varepsilon$-circles joins the exact same cluster**, along with their adjacent Border Instances!

---

### 2.2 Hand-Worked Numerical Example B: Tracing DBSCAN by Hand (`eps = 1.5`, `min_samples = 3`)

Given **8 points** in 2D space:
- $P_1(0.0, 0.0),\; P_2(1.0, 0.0),\; P_3(0.5, 0.8),\; P_4(2.3, 0.0)$
- $P_5(5.0, 0.0),\; P_6(6.0, 0.0),\; P_7(5.5, 0.9)$
- $P_8(8.0, 4.0)$

Check every point's $\varepsilon = 1.5$ neighborhood (`count >= 3` $\implies$ **Core**!):

| Point | Points within distance $\le 1.5$ (including self!) | Count | Role | Assigned Label |
| :-: | :--- | :-: | :--- | :-: |
| **$P_1(0.0, 0.0)$** | $P_1(0.00),\; P_2(1.00),\; P_3(\sqrt{.25+.64}=0.94)$ | `3` | **Core** | **Cluster `0`** |
| **$P_2(1.0, 0.0)$** | $P_1(1.00),\; P_2(0.00),\; P_3(0.94),\; P_4(1.30)$ | `4` | **Core** | **Cluster `0`** |
| **$P_3(0.5, 0.8)$** | $P_1(0.94),\; P_2(0.94),\; P_3(0.00)$ | `3` | **Core** | **Cluster `0`** |
| **$P_4(2.3, 0.0)$** | $P_2(1.30),\; P_4(0.00)$ *(since $d(P_4, P_3) = \sqrt{1.8^2+0.8^2} = 1.97 > 1.5$!)* | `2 < 3` | **Border** (nbr of Core $P_2$) | **Cluster `0`** |
| **$P_5(5.0, 0.0)$** | $P_5(0.00),\; P_6(1.00),\; P_7(\sqrt{.25+.81}=1.03)$ | `3` | **Core** | **Cluster `1`** |
| **$P_6(6.0, 0.0)$** | $P_5(1.00),\; P_6(0.00),\; P_7(1.03)$ | `3` | **Core** | **Cluster `1`** |
| **$P_7(5.5, 0.9)$** | $P_5(1.03),\; P_6(1.03),\; P_7(0.00)$ | `3` | **Core** | **Cluster `1`** |
| **$P_8(8.0, 4.0)$** | $P_8(0.00)$ only ($d(P_8, P_6) = \sqrt{2^2+4^2} = 4.47$) | `1 < 3` | **Noise!** | **`-1` (Outlier)** |

Look how cleanly DBSCAN discovered **$k = 2$ clusters (`0` and `1`) + 1 outlier (`-1`)** without EVER asking for $k$!

### 2.3 DBSCAN Limitations & HDBSCAN (2025 Edition Upgrade!)
1. **No `.predict(X_new)` method**: To classify unseen URLs, Géron (Ch. 8, pp. 266–267) fits a `KNeighborsClassifier` strictly on `dbscan.components_` (the **Core Instances**!) and flags queries whose nearest core distance exceeds `eps` as `-1` (anomaly)!
2. **Varying Cluster Densities Break Fixed `eps`**: One global `eps` cannot cleanly capture both a super-tight high-density cluster and a wider low-density cluster!
3. **2025 Upgrade — `sklearn.cluster.HDBSCAN` (Hierarchical DBSCAN)** (Géron, Ch. 8, p. 267): Builds a density-based mutual-reachability hierarchy across *all* `eps` scales and extracts the most persistent clusters—automatically finding clusters of **varying densities** without tuning `eps`!

---

## 3. Gaussian Mixture Models (GMM): Soft Probabilistic Ellipses

**Gaussian Mixture Models (`GaussianMixture`)** assume every data point was generated by selecting one of $k$ **Gaussian (bell-curve) distributions**, each parameterized by (Géron, Ch. 8, pp. 269–278):
- Mixing weight $\pi_j$ ($\sum_{j=1}^k \pi_j = 1$)
- Mean center vector $\boldsymbol{\mu}_j$
- Covariance matrix $\boldsymbol{\Sigma}_j$ (allowing **stretched, rotated elliptical shapes**!)

$$p(\mathbf{x}) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}\bigl(\mathbf{x} \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j\bigr)$$

### 3.1 The Expectation–Maximization (EM) Algorithm (Soft Cousin of K-Means!)
Just like K-Means' Assign/Update loop, GMM trains via **EM** to maximize total dataset log-likelihood $\sum_{i=1}^m \log p(\mathbf{x}^{(i)})$:
1. **E-Step (Expectation — Soft Assignment)**: Compute the posterior **responsibility** $\gamma_{ij}$ that Gaussian $j$ generated point $\mathbf{x}^{(i)}$:
   $$\gamma_{ij} = \frac{\pi_j \, \mathcal{N}(\mathbf{x}^{(i)} \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}{\sum_{c=1}^{k} \pi_c \, \mathcal{N}(\mathbf{x}^{(i)} \mid \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)}$$
2. **M-Step (Maximization — Weighted Update)**: Update every Gaussian's weight, mean, and covariance using soft weights $\gamma_{ij}$ (with effective cluster size $N_j = \sum_{i=1}^m \gamma_{ij}$):
   $$\pi_j^{\text{new}} = \frac{N_j}{m}, \qquad \boldsymbol{\mu}_j^{\text{new}} = \frac{1}{N_j} \sum_{i=1}^{m} \gamma_{ij} \mathbf{x}^{(i)}, \qquad \boldsymbol{\Sigma}_j^{\text{new}} = \frac{1}{N_j} \sum_{i=1}^{m} \gamma_{ij} (\mathbf{x}^{(i)} - \boldsymbol{\mu}_j^{\text{new}})(\mathbf{x}^{(i)} - \boldsymbol{\mu}_j^{\text{new}})^T$$

---

### 3.2 Hand-Worked Numerical Example C: 1 Iteration of EM on a 1D GMM + BIC/AIC

Consider 4 points $x = [1.0,\; 4.0,\; 5.0,\; 8.0]$ and **$k = 2$** Gaussians initialized symmetrically with:
$$\pi_1 = 0.5,\; \mu_1 = 2.5,\; \sigma_1 = 2.0 \;(\sigma_1^2 = 4.0), \qquad \pi_2 = 0.5,\; \mu_2 = 6.5,\; \sigma_2 = 2.0 \;(\sigma_2^2 = 4.0)$$

Recall the 1D Gaussian density $\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, where $\frac{1}{\sqrt{2\pi}(2)} = \frac{0.39894}{2} = \mathbf{0.19947}$.

#### Step 1: E-Step (Compute Weighted Likelihoods $\pi_j \mathcal{N}$ & Responsibilities $\gamma_{ij}$)
- At **$x_1 = 1.0$**:
  - $\ell_1 = 0.5 \times 0.19947 \exp\!\left(-\frac{(1-2.5)^2}{8}\right) = 0.09974 \exp(-0.28125) = \mathbf{0.07528}$
  - $\ell_2 = 0.5 \times 0.19947 \exp\!\left(-\frac{(1-6.5)^2}{8}\right) = 0.09974 \exp(-3.78125) = \mathbf{0.00227}$
  - Total $p(1.0) = 0.07755 \implies \gamma_{1,1} = \frac{0.07528}{0.07755} = \mathbf{0.9707}$, $\quad \gamma_{1,2} = \mathbf{0.0293}$.
- At **$x_2 = 4.0$** (near overlap!):
  - $\ell_1 = 0.09974 \exp\!\left(-\frac{1.5^2}{8}\right) = \mathbf{0.07528}$, $\quad \ell_2 = 0.09974 \exp\!\left(-\frac{(-2.5)^2}{8}\right) = \mathbf{0.04566}$
  - Total $p(4.0) = 0.12094 \implies \gamma_{2,1} = \frac{0.07528}{0.12094} = \mathbf{0.6225}$, $\quad \gamma_{2,2} = \mathbf{0.3775}$.
- By symmetry at **$x_3 = 5.0$**: $\gamma_{3,1} = \mathbf{0.3775}$, $\gamma_{3,2} = \mathbf{0.6225}$ ($p = 0.12094$).
- By symmetry at **$x_4 = 8.0$**: $\gamma_{4,1} = \mathbf{0.0293}$, $\gamma_{4,2} = \mathbf{0.9707}$ ($p = 0.07755$).

#### Step 2: M-Step (Update Parameters Using Soft Responsibilities!)
- Effective sample counts: $N_1 = 0.9707 + 0.6225 + 0.3775 + 0.0293 = \mathbf{2.0000}$, $N_2 = \mathbf{2.0000}$.
- Updated mixing weights: $\pi_1^{\text{new}} = \frac{2.0}{4} = \mathbf{0.5000}$, $\pi_2^{\text{new}} = \mathbf{0.5000}$.
- Updated means (weighted averages!):
  $$\mu_1^{\text{new}} = \frac{0.9707(1) + 0.6225(4) + 0.3775(5) + 0.0293(8)}{2.0000} = \frac{5.5826}{2} = \mathbf{2.7913}$$
  $$\mu_2^{\text{new}} = \frac{0.0293(1) + 0.3775(4) + 0.6225(5) + 0.9707(8)}{2.0000} = \frac{12.4174}{2} = \mathbf{6.2087}$$
- Updated variance for Cluster 1:
  $$(\sigma_1^2)^{\text{new}} = \frac{0.9707(1-2.7913)^2 + 0.6225(4-2.7913)^2 + 0.3775(5-2.7913)^2 + 0.0293(8-2.7913)^2}{2.0} = \mathbf{3.3306}$$

### 3.3 Selecting $k$ in GMMs: BIC vs. AIC (Not Silhouette!) & Anomaly Detection
- Why can't you just maximize log-likelihood $\log L$? Just like Inertia, adding more Gaussians always raises $\log L$!
- Instead, minimize **BIC** or **AIC** (Géron, Ch. 8, pp. 276–278), which penalize extra parameters $p$:
  $$\text{BIC} = \log(m) \cdot p - 2 \log(\hat{L}), \qquad \text{AIC} = 2 p - 2 \log(\hat{L})$$
  Because $\log(m) > 2$ whenever $m \ge 8$, **BIC penalizes complex models more heavily than AIC**, favoring simpler, cleaner $k$!
- **Covariance Constraints (`covariance_type`)**:
  - `"full"` (default): Arbitrary rotated ellipses (most expressive, quadratic $O(k n^2)$ parameters!).
  - `"tied"`: All $k$ clusters share the exact same elliptical shape/orientation.
  - `"diag"`: Axis-aligned ellipses (no tilted diagonal correlations).
  - `"spherical"`: Circles (like soft K-Means!).
- **GMM Anomaly Detection**: Compute log probability density `gm.score_samples(X)`—points falling below the `2nd` percentile (`np.percentile(densities, 2)`) sit in low-density deserts and get flagged as **Anomalies** (e.g., bizarre zero-day phishing URL structures never seen before)!
- **Bayesian GMM (`BayesianGaussianMixture`)**: Give it an upper bound like `n_components=10`, and it automatically shrinks unnecessary cluster weights down to `0`!

---

## 3B. Textbook Tour: Other Clustering & Anomaly Algorithms (Géron, Ch. 8, pp. 267–279)

Beyond K-Means, Agglomerative, DBSCAN/HDBSCAN, and GMM, Géron highlights four specialized clustering methods and four dedicated anomaly detectors:

### Other Clustering Algorithms in Scikit-Learn
1. **BIRCH (`Birch`)**: Built for **huge datasets** with moderate feature count ($n < 20$); constructs a memory-compact **Clustering Feature (CF) Tree** in a single pass—often faster than batch K-Means with comparable inertia!
2. **Mean-Shift (`MeanShift`)**: Places a sliding bandwidth sphere at every point and shifts each circle toward the local weighted mean (mode-seeking) until spheres converge to local density peaks. Automatically determines $k$ and captures arbitrary shapes, **but scales poorly ($O(m^2)$)** and fails if density varies.
3. **Affinity Propagation (`AffinityPropagation`)**: Points exchange "responsibility" and "availability" messages until representative **exemplars** emerge (`k` chosen automatically!). Great for small graph/similarity matrices, **terrible scaling ($O(m^2)$)** on large datasets.
4. **Spectral Clustering (`SpectralClustering`)**: Builds a k-NN similarity graph, computes the top eigenvectors of the **Graph Laplacian** (embedding points onto low-dimensional connected manifolds), then runs K-Means! Captures intricate non-convex clusters, **but doesn't scale well to large $m$** or uneven cluster sizes.

### Master "Which Clustering Algorithm Should I Pick?" Guide

| Scenario | Recommended Algorithm | Why? |
| :--- | :--- | :--- |
| Large tabular dataset, roughly spherical clusters | **`KMeans` / `MiniBatchKMeans`** | Fast $O(m \cdot k \cdot n)$, scales to millions |
| Need a taxonomy tree / unknown $k$ on $< 20\text{k}$ rows | **`AgglomerativeClustering(linkage="ward")`** | Clean Dendrogram + sparse `kneighbors_graph` scaling |
| Arbitrary curved shapes (rings, moons) + outliers | **`DBSCAN`** or **`HDBSCAN`** | Automatically finds $k$, labels noise `-1` (`HDBSCAN` handles varying density!) |
| Tilted elliptical clusters + soft probs / density anomaly | **`GaussianMixture` (GMM)** | Full covariance $\boldsymbol{\Sigma}_k$, select $k$ via **BIC/AIC** |
| Dedicated high-dimensional tabular outlier detection | **`IsolationForest`** / **`LocalOutlierFactor`** | Fast random tree path isolation (`IF`) or local density ratio (`LOF`) |

---

## 4. Full Runnable Scikit-Learn Comparison (Case Study 168 + Non-Convex Shapes)

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.metrics import silhouette_score

df = pd.read_csv("data/phishing_urls.csv")
feature_cols = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X_scaled = StandardScaler().fit_transform(df[feature_cols])

# 1. Agglomerative Clustering across linkage types (with sparse KNN connectivity for speed)
connectivity = kneighbors_graph(X_scaled, n_neighbors=15, include_self=False)
for link in ["ward", "complete", "average", "single"]:
    conn = connectivity if link == "ward" else None
    agg = AgglomerativeClustering(n_clusters=3, linkage=link, connectivity=conn)
    lbls = agg.fit_predict(X_scaled)
    print(f"Agglomerative ({link:8s}) | Cluster sizes={np.bincount(lbls)} | Sil={silhouette_score(X_scaled, lbls):.4f}")

# 2. DBSCAN + Out-of-Sample Prediction via Core-Instance KNN (Géron Ch. 8 pattern!)
# At eps=0.35 on Case Study 168: finds 6 dense URL clusters and isolates 62 anomalous URLs (-1)
db = DBSCAN(eps=0.35, min_samples=10).fit(X_scaled)
n_clusters = len(set(db.labels_) - {-1})
n_noise = int(np.sum(db.labels_ == -1))
print(f"\nDBSCAN found {n_clusters} dense URL clusters and {n_noise} outlier URLs (-1)")

knn_core = KNeighborsClassifier(n_neighbors=1)
knn_core.fit(db.components_, db.labels_[db.core_sample_indices_])
dists, idxs = knn_core.kneighbors(X_scaled[:5], n_neighbors=1)
preds = np.where(dists.ravel() <= 0.35, db.labels_[db.core_sample_indices_][idxs.ravel()], -1)
print("DBSCAN Core-KNN predictions on first 5 URLs:", preds)

# 3. HDBSCAN (2025 edition! Handles varying density automatically)
hdb = HDBSCAN(min_cluster_size=20).fit(X_scaled)
print(f"HDBSCAN found {len(set(hdb.labels_) - {-1})} clusters and {np.sum(hdb.labels_ == -1)} noise URLs")

# 4. Gaussian Mixture Model: BIC/AIC selection & Log-Density Anomaly Detection
print("\nGMM Model Selection:")
for k in range(2, 7):
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=42).fit(X_scaled)
    print(f"k={k} | BIC={gm.bic(X_scaled):8.1f} | AIC={gm.aic(X_scaled):8.1f}")

best_gm = GaussianMixture(n_components=4, n_init=5, random_state=42).fit(X_scaled)
densities = best_gm.score_samples(X_scaled)
threshold = np.percentile(densities, 2)
anomalies = df[densities < threshold]
print(f"\nFlagged {len(anomalies)} bottom-2% density anomaly URLs (threshold={threshold:.2f})")

# 5. Bayesian GMM auto-pruning unnecessary components
bgm = BayesianGaussianMixture(n_components=10, n_init=5, random_state=42).fit(X_scaled)
print("Bayesian GMM active weights (>1%):", np.round(bgm.weights_[bgm.weights_ > 0.01], 3))
```

---

## 5. Common Pitfalls & Exam Traps

1. **Calling `.predict(X_new)` on `AgglomerativeClustering` or `DBSCAN`**: Neither class implements `.predict()` in Scikit-Learn! They only have `.fit_predict(X)`. To classify new points after DBSCAN, train a classifier (e.g., `KNeighborsClassifier`) on `dbscan.components_` with distance cutoff `eps`.
2. **Using Single Linkage on Noisy Tabular Data**: Single linkage causes catastrophic **chaining**—producing one giant 995-URL cluster and five 1-URL outlier clusters! Use `linkage="ward"` (default) for tabular numerical data.
3. **Confusing `min_samples` in DBSCAN with "minimum cluster size"**: `min_samples` is the density requirement inside a **single $\varepsilon$-ball** around one point (a cluster can have fewer than `min_samples`? Wait—a Core point must have $\ge \text{min\_samples}$ points in its $\varepsilon$-neighborhood, so any cluster has at least `min_samples` points, though `HDBSCAN`'s `min_cluster_size` explicitly sets total cluster size!).
4. **Assuming Lower BIC/AIC Means Better *Supervised* Accuracy**: BIC/AIC measure generative density fit $p(\mathbf{x})$, not supervised separation $p(y \mid \mathbf{x})$! And remember **smaller** BIC/AIC = better (unlike Silhouette Score where **larger** = better!).
5. **Forgetting Feature Scaling Before Hierarchical, DBSCAN, or GMM**: Unscaled `domain_age_days` (`1..9500`) ruins `eps` balls (all points look `>100` apart unless `eps` is huge!) and causes numerical covariance ill-conditioning in GMM!
6. **Using K-Means Silhouette Score on Non-Spherical DBSCAN Clusters**: Silhouette uses straight Euclidean centroid-like distances to cluster centers—it unfairly penalizes crescent moons and rings found by DBSCAN! Use **Density-Based Clustering Validation (DBCV)** or visual inspection for curved shapes.

---

## 6. Tough External Examiner Viva Q&As (Module VII — Part 2)

### Q1. Contrast **Single Linkage** vs. **Complete Linkage** vs. **Ward's Linkage** in Agglomerative Clustering. When does each shine or fail?
**Answer**:
- **Single (`min` distance)**: Can discover arbitrary elongated/curved clusters, **but fails badly on noisy data due to the chaining effect** (one bridge point merges two distinct groups).
- **Complete (`max` distance)**: Prevents chaining and yields tight equal-diameter spheres, **but gets distorted by extreme outliers** on cluster edges.
- **Ward's (min $\Delta \text{SSE}$)**: Merges clusters increasing total Inertia the least—resistant to chaining, creates balanced compact clusters, and is Scikit-Learn's default for Euclidean tabular data, **though restricted to convex/spherical shapes**.

### Q2. How do you determine the optimal number of clusters $k$ from a Dendrogram without passing `n_clusters` beforehand?
**Answer**: Plot the Dendrogram with `distance_threshold=0, n_clusters=None` and slice horizontally across the **tallest uninterrupted vertical stems** (the largest jump in merge distance between consecutive levels). The number of vertical lines intersected by that horizontal cut is the natural $k$!

### Q3. Why does `AgglomerativeClustering` scale poorly ($O(m^3)$ time / $O(m^2)$ RAM) and how did Géron recommend scaling it?
**Answer**: Storing an all-pairs distance matrix of $m$ points takes $O(m^2)$ memory (impossible for $m = 200,000$!) and updating merges takes up to $O(m^3)$ time (or $O(m^2 \log m)$ with heaps). Géron (Ch. 8, p. 267) recommends passing a sparse **`connectivity` matrix** (via `sklearn.neighbors.kneighbors_graph()`) so the algorithm only merges adjacent graph neighbors!

### Q4. Suppose `DBSCAN` classifies `90%` of your bank URLs as `-1` (Noise). What went wrong, and which hyperparameter fixes it?
**Answer**: Your neighborhood radius **`eps` is too small** (or `min_samples` is too huge, or features weren't scaled with `StandardScaler`!). Almost no point finds `min_samples` neighbors inside radius `eps`. Solution: Scale features first, plot the **k-distance graph** (distances to each point's `k = min_samples - 1` nearest neighbor sorted ascending), and pick `eps` right at the **elbow/knee** where distances jump sharply!

### Q5. Why can't vanilla `DBSCAN` cluster two neighborhoods if one is a super-tight cluster (`spacing ~ 0.1`) and the other is a loose broad cluster (`spacing ~ 1.5`), and what modern variant fixes this?
**Answer**: DBSCAN uses a single global fixed radius `eps` and `min_samples`. Setting `eps = 0.2` fractures the loose cluster into noise (`-1`), while setting `eps = 1.6` merges the tight cluster with surrounding noise! **`HDBSCAN` (`sklearn.cluster.HDBSCAN`)** fixes this by transforming distances using core-distance reachability across all density scales and extracting stable persistent clusters across varying densities.

### Q6. Explain why a **Gaussian Mixture Model (GMM)** can separate tilted overlapping ellipses that **K-Means** completely ruins.
**Answer**: K-Means implicitly assumes all clusters are isotropic spheres with identical diagonal covariance ($\boldsymbol{\Sigma}_j = \sigma^2 \mathbf{I}$), creating straight perpendicular Voronoi boundaries. A GMM with `covariance_type="full"` learns an independent **covariance matrix $\boldsymbol{\Sigma}_j$** for every cluster—capturing rotated axes, unequal variances (wide vs narrow clusters), and soft Mahalanobis-distance boundaries!

### Q7. How are **K-Means** and **GMM EM** mathematically related?
**Answer**: K-Means is literally the **hard-assignment spherical limit** of GMM EM! If you fix all GMM covariance matrices to $\epsilon \mathbf{I}$ and let $\epsilon \to 0$, the Gaussian responsibilities $\gamma_{ij}$ harden into `{0, 1}` one-hot assignments to the nearest Euclidean centroid—recovering Lloyd's K-Means algorithm identically!

### Q8. How does **GMM Anomaly Detection** work (`gm.score_samples`), and what is the difference between **Anomaly Detection** and **Novelty Detection**? (Géron, Ch. 8, pp. 274–275)
**Answer**: `gm.score_samples(X)` returns the log probability density $\log p(\mathbf{x})$ at each point; points below a chosen percentile threshold (e.g., bottom `2%`) are flagged as outliers.
- **Anomaly Detection**: Training data *already contains* contaminated outliers mixed in—we isolate points sitting in low-density regions.
- **Novelty Detection**: Training data is guaranteed **100% clean** (only normal legitimate bank URLs)—the model learns normality boundaries and flags brand-new anomalous test instances later!

### Q9. Why does **BIC** prefer simpler models (fewer clusters $k$) compared to **AIC** when evaluating `GaussianMixture`?
**Answer**: Comparing $\text{BIC} = p \ln(m) - 2\ln(\hat{L})$ vs. $\text{AIC} = 2p - 2\ln(\hat{L})$: whenever dataset size $m \ge 8$, $\ln(m) > 2$ (for Case Study 168's $m=1,000$, $\ln(1000) \approx 6.91$, which is **3.45× heavier penalty per parameter** than AIC!). Adding an extra full-covariance Gaussian adds $1 + n + \frac{n(n+1)}{2}$ parameters, so BIC rejects extra clusters unless log-likelihood improves dramatically!

### Q10. What happens to `GaussianMixture(covariance_type="full")` if you have 500 features (`n = 500`) and only 1,000 samples (`m = 1,000`)? How do you fix it?
**Answer**: Each cluster's covariance matrix $\boldsymbol{\Sigma}_j$ is $500 \times 500$, requiring $\frac{500 \times 501}{2} = \mathbf{125,250}$ parameters *per cluster*! With only 1,000 samples, EM badly overfits, matrices become singular, and log-likelihood blows up! **Fixes**: (1) Reduce dimensions first with **PCA** (Module VIII), or (2) Constrain covariance via `covariance_type="diag"` or `"tied"`, or increase `reg_covar`.
