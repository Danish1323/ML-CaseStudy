# Module V (Part 2): Decision Trees & The CART Algorithm

> **Syllabus Alignment**: *Module V — Supervised Learning: Classification (Decision Trees).*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (O'Reilly, 2025), **Chapter 5: Decision Trees** (pp. 179–193).  
> **Case Study 168 Connection**: `DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)` provides crisp, non-linear, scale-invariant rule boundaries inside our Soft Voting Ensemble (`0.9852` Test F1 solo) in [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb).

---

## 0. The Big Picture: Rule-Based "White-Box" Intelligence

In Part 1, we saw two extremes:
- **Logistic Regression** fits one smooth global hyperplane (`0.9429` Test F1 on Case Study 168).
- **KNN** remembers all training URLs and votes locally (`0.9901` Test F1), but cannot easily explain *why* a URL was blocked beyond listing 7 similar rows.

**Decision Trees** occupy a sweet spot: they learn **non-linear, hierarchical `if-else` rules automatically from data**, require **zero feature scaling**, execute inference in microseconds ($O(\log_2 m)$ comparisons), and act as **White-Box Models** (Géron, Ch. 5, p. 182)—meaning a bank compliance auditor can read every exact decision rule in plain English!

---

## 1. Level 0 Intuition: The "20 Questions" Game for Data

### Analogy: Airport Customs Triage
Imagine a customs officer inspecting arriving travelers using a quick flowchart:
1. **Root Question**: *Has the passenger traveled internationally in the last 24 hours?*
   - **Yes** $\to$ Ask: *Is bag weight > 30 kg?*
   - **No** $\to$ Ask: *Was ticket bought in cash 1 hour before flight?*

Notice the key idea:
- You don't ask random questions! You always ask the **single sharpest question first**—the one that separates suspicious travelers from normal passengers as cleanly as possible!
- Each answer splits the remaining travelers into two purer groups, until every group is clean enough to reach a verdict.

### Anatomy of a Scikit-Learn Decision Tree (Terminology Cold!)
1. **Root Node (Depth 0)**: The topmost node containing all $m$ training instances (`samples = 800` in Case Study 168).
2. **Internal (Decision) Nodes**: Split nodes that test a single feature against a single threshold (`domain_age_days <= 219.50`).
3. **Branches**: Always strictly **2 branches** in Scikit-Learn (`True` $\to$ Left Child, `False` $\to$ Right Child).
4. **Leaf (Terminal) Nodes**: Nodes with no children. Each leaf stores:
   - **`samples`**: Number of training instances that landed in this leaf.
   - **`value`**: Class distribution vector `[n_class0, n_class1]` (e.g., `[4, 334]`).
   - **`gini` (or `entropy`)**: Remaining impurity of that leaf.
   - **`class`**: Majority class (`argmax(value)`).

#### Estimating Class Probabilities (`predict_proba`)
When a new URL traverses down the tree and lands in a leaf with `value = [4, 334]` (total `338` training URLs):
$$\hat{P}(y = 0 \mid \mathbf{x}) = \frac{4}{338} \approx 0.0118, \qquad \hat{P}(y = 1 \mid \mathbf{x}) = \frac{334}{338} \approx 0.9882$$
*(Géron, Ch. 5, p. 183)*: Any two test URLs landing in the **same leaf** get the **exact same predicted probability**—creating piecewise-constant probability rectangles across feature space!

---

## 2. How Scikit-Learn Trains a Tree: The CART Algorithm

Scikit-Learn trains Decision Trees using **CART (Classification and Regression Trees)** (Breiman et al., 1984; Géron, Ch. 5, pp. 183–185).

> **Crucial Architectural Distinction**: Older tree algorithms like **ID3** and **C4.5** allowed *multi-way splits* (e.g., splitting a categorical column with 5 values into 5 branches at once). **CART always builds strictly BINARY trees**—every node has at most 2 children!

### 2.1 The CART Classification Cost Function

At any node containing $m$ samples, CART searches over **every feature $k \in \{1, \dots, n\}$** and **every midpoint threshold $t_k$** between adjacent sorted feature values, picking the pair $(k, t_k)$ that minimizes the **weighted sum of child impurities**:

$$J(k, t_k) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$

where:
- $m_{\text{left}}$ = number of instances satisfying $x_k \le t_k$.
- $m_{\text{right}} = m - m_{\text{left}}$ = number of instances satisfying $x_k > t_k$.
- $G_{\text{left}}, G_{\text{right}}$ = impurity of the left and right child subsets.

---

### 2.2 Impurity Criteria: Gini Impurity vs. Shannon Entropy

Let $p_{i,c}$ be the fraction of class-$c$ samples among the $m_i$ samples inside node $i$:

#### 1. Gini Impurity (Default: `criterion="gini"`)
$$G_i = 1 - \sum_{c=1}^{C} p_{i,c}^2$$
- **Intuition**: Probability that if you randomly pick two items from node $i$ (with replacement) and label one randomly using the node's class distribution, they disagree!
- **Bounds for Binary Classification ($C = 2$)**:
  - **Pure node** (`[50, 0]` or `[0, 50]`): $G = 1 - (1^2 + 0^2) = \mathbf{0.0}$ (minimum impurity!).
  - **Worst 50/50 split** (`[25, 25]`): $G = 1 - (0.5^2 + 0.5^2) = \mathbf{0.5}$ (maximum impurity!).
  - *(For $C$ classes, max Gini is $1 - 1/C$, e.g., $2/3 = 0.667$ for 3 balanced classes.)*

#### 2. Shannon Entropy (`criterion="entropy"` or `"log_loss"`)
Originating from Claude Shannon's Information Theory, Entropy measures the average **surprise / disorder (in bits)** required to encode a sample's class inside node $i$:
$$H_i = -\sum_{\substack{c=1 \\ p_{i,c} \neq 0}}^{C} p_{i,c} \log_2(p_{i,c})$$
*(Convention: $0 \log_2 0 = 0$.)*
- **Pure node** (`[0, 50]`): $H = -(1 \log_2 1) = \mathbf{0.0}$ bits (zero uncertainty!).
- **Worst 50/50 split** (`[25, 25]`): $H = -(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = -(0.5(-1) + 0.5(-1)) = \mathbf{1.0}$ bit!

When using Entropy, minimizing weighted child entropy $J_H(k, t_k)$ is mathematically identical to maximizing **Information Gain (IG)**:
$$\text{IG}(k, t_k) = H_{\text{parent}} - \left(\frac{m_{\text{left}}}{m} H_{\text{left}} + \frac{m_{\text{right}}}{m} H_{\text{right}}\right)$$

#### Gini vs. Entropy: Which Should You Choose? (Géron, Ch. 5, p. 185)
- **98% of the time they produce practically identical trees!**
- **Gini Impurity** is slightly faster to compute (squaring floats is faster than computing $\log_2$), so it is Scikit-Learn's default.
- When they differ, **Gini** slightly tends to isolate the single most frequent class in its own pure branch, whereas **Entropy** tends to produce slightly more balanced trees.

---

### 2.3 Why CART Is Greedy (and Why Optimal Trees Are NP-Complete)

Finding the globally optimal Decision Tree (minimum expected depth/cost over all possible multi-level trees) is proven to be an **NP-Complete** problem ($O(\exp(m))$ search space). Therefore, CART uses a **Greedy Top-Down Heuristic**:
- At depth 0, it picks the split $(k, t_k)$ that minimizes impurity *right now* (one step ahead), without checking whether a slightly worse split at depth 0 might unlock a miraculous pure split at depth 2!
- **Training Complexity**: Evaluating all $n$ features across $m$ sorted points takes $O(n \cdot m \log_2 m)$! (Setting `presort` is deprecated; sklearn builds sorted indices efficiently, and `max_features` reduces $n$ per split.)
- **Prediction Complexity**: Traversing a balanced binary tree of $m$ samples takes only **$O(\log_2 m)$** comparisons—independent of the number of features $n$! For 1,000,000 rows, $\log_2(10^6) \approx 20$ integer comparisons!

---

## 3. Step-by-Step Hand-Worked Numerical Example: Training CART From Scratch

Let's hand-build a Decision Tree on a **10-URL phishing mini-dataset** using two features: `domain_age_days` and `digit_count` (balanced: 5 Legitimate `0`, 5 Phishing `1`):

| URL ID | `domain_age_days` | `digit_count` | `is_phishing` ($y$) | Notes |
| :-: | :-: | :-: | :-: | :--- |
| $U_1$ | `45` | `12` | `1` (Phish) | Young spoofed domain, many digits |
| $U_2$ | `90` | `10` | `1` (Phish) | Young domain, many digits |
| $U_3$ | `120` | `1` | `0` (Legit) | Young partner portal, clean URL |
| $U_4$ | `180` | `4` | `1` (Phish) | Stealthy young phishing URL |
| $U_5$ | `210` | `14` | `1` (Phish) | Raw IP / query phishing URL |
| $U_6$ | `400` | `2` | `0` (Legit) | Clean bank URL |
| $U_7$ | `1200` | `8` | `0` (Legit) | Legitimate promo link (`?utm=...`) |
| $U_8$ | `1500` | `7` | `1` (Phish) | Compromised older domain! |
| $U_9$ | `2500` | `13` | `0` (Legit) | Legit deep article with tracking IDs |
| $U_{10}$ | `4000` | `5` | `0` (Legit) | Established banking FAQ |

### Step 1: Compute Root Node Impurity ($m = 10$, Class Counts `[5 Legit, 5 Phish]`)
- **Gini at Root**:
  $$G_0 = 1 - \left(\frac{5}{10}\right)^2 - \left(\frac{5}{10}\right)^2 = 1 - 0.25 - 0.25 = \mathbf{0.5000}$$
- **Entropy at Root**:
  $$H_0 = -\left[0.5 \log_2(0.5) + 0.5 \log_2(0.5)\right] = \mathbf{1.0000\text{ bit}}$$

### Step 2: Evaluate Candidate Splits at Root (Depth 0)

#### Candidate A: `domain_age_days <= 305.0` (midpoint between `210` and `400`)
- **Left Child** ($U_1, U_2, U_3, U_4, U_5$, $m_L = 5$): counts **`[1 Legit, 4 Phish]`**
  $$G_L = 1 - \left(\frac{1}{5}\right)^2 - \left(\frac{4}{5}\right)^2 = 1 - 0.04 - 0.64 = \mathbf{0.3200}$$
- **Right Child** ($U_6, U_7, U_8, U_9, U_{10}$, $m_R = 5$): counts **`[4 Legit, 1 Phish]`**
  $$G_R = 1 - \left(\frac{4}{5}\right)^2 - \left(\frac{1}{5}\right)^2 = 1 - 0.64 - 0.04 = \mathbf{0.3200}$$
- **CART Weighted Gini Cost**:
  $$J_{\text{Gini}}(\text{age} \le 305.0) = \frac{5}{10}(0.3200) + \frac{5}{10}(0.3200) = \mathbf{0.3200}$$
  *(Gini reduction / gain $= 0.5000 - 0.3200 = 0.1800$!)*

Let's also check **Entropy & Information Gain** on this same split:
- $H_L = -(0.2 \log_2 0.2 + 0.8 \log_2 0.8) = -(0.2(-2.3219) + 0.8(-0.3219)) = 0.4644 + 0.2575 = \mathbf{0.7219\text{ bits}}$
- $H_R = -(0.8 \log_2 0.8 + 0.2 \log_2 0.2) = \mathbf{0.7219\text{ bits}}$
- Weighted Entropy $= \frac{5}{10}(0.7219) + \frac{5}{10}(0.7219) = \mathbf{0.7219}$
- **Information Gain**: $\text{IG} = 1.0000 - 0.7219 = \mathbf{0.2781\text{ bits}}$.

#### Candidate B: Best `digit_count` Split — `digit_count <= 3.0` (midpoint between `2` and `4`)
- **Left Child** ($U_3, U_6$, $m_L = 2$): counts **`[2 Legit, 0 Phish]`** $\implies G_L = 1 - 1^2 - 0^2 = \mathbf{0.0000}$ (Pure!)
- **Right Child** (remaining 8 URLs, $m_R = 8$): counts **`[3 Legit, 5 Phish]`**
  $$G_R = 1 - \left(\frac{3}{8}\right)^2 - \left(\frac{5}{8}\right)^2 = 1 - \frac{9}{64} - \frac{25}{64} = \frac{30}{64} = \mathbf{0.4688}$$
- **CART Weighted Gini Cost**:
  $$J_{\text{Gini}}(\text{digits} \le 3.0) = \frac{2}{10}(0.0000) + \frac{8}{10}(0.46875) = \mathbf{0.3750}$$
  *(And Entropy cost: $\frac{2}{10}(0) + \frac{8}{10}(0.9544) = 0.7635 \implies \text{IG} = 0.2365$.)*

#### Winner at Root (Depth 0):
Since $0.3200 < 0.3750$ (and $\text{IG } 0.2781 > 0.2365$), **BOTH Gini and Entropy pick `domain_age_days <= 305.0`** as the Root Node!

### Step 3: Split Depth 1 Left Child (`domain_age_days <= 305.0`, $m=5$, `[1 Legit, 4 Phish]`, $G=0.3200$)
The 5 URLs here are: $U_3(120, \text{digits}=1, y=0)$ and $U_1, U_2, U_4, U_5$ ($\text{digits} \in \{4, 10, 12, 14\}$, all $y=1$).
- Test split **`digit_count <= 2.5`** (midpoint between `1` and `4`):
  - **Left** ($U_3$): `[1 Legit, 0 Phish]` $\implies G_L = \mathbf{0.0000}$
  - **Right** ($U_1, U_2, U_4, U_5$): `[0 Legit, 4 Phish]` $\implies G_R = \mathbf{0.0000}$
  - **CART Cost**: $J = \frac{1}{5}(0) + \frac{4}{5}(0) = \mathbf{0.0000}$! **100% Pure Leaves!**

### Step 4: Observe Regularization on Depth 1 Right Child (`domain_age_days > 305.0`, $m=5$, `[4 Legit, 1 Phish]`)
Look at the 5 URLs on the right: `digits = {2(L), 5(L), 7(Phish: U8), 8(L), 13(L)}`.
- **Without Regularization (`max_depth=None, min_samples_leaf=1`)**:
  - Depth 1 splits `digit_count <= 6.0` $\to$ Left pure `[2, 0]`, Right `[2, 1]` ($G=0.4444$).
  - Depth 2 splits `digit_count <= 7.5` $\to$ Left pure `[0, 1]` ($U_8$ isolated alone!), Right pure `[2, 0]`.
  - Now **Depth 2 predicts 100% Phishing (`[0, 1]`) for ANY old URL with exactly 7 digits**, purely memorizing ONE compromised domain $U_8$!
- **With Regularization (`max_depth=2, min_samples_leaf=2`)**:
  - The tree **cannot** split `[2, 1]` into `[0, 1]` and `[2, 0]` because `[0, 1]` violates `min_samples_leaf=2`!
  - So it stops at Depth 2 with leaf `[2, 1]` $\implies$ predicts **Legitimate (`0`)** with smoother probability $\hat{P}(\text{Phishing}) = 1/3 = \mathbf{33.3\%}$!

### Step 5: Visualizing Our Hand-Worked CART Tree (Unconstrained vs. Regularized)

```mermaid
flowchart TD
    Root["Depth 0: domain_age_days <= 305.0?<br/>samples=10, value=[5, 5], Gini=0.500"]
    Root -->|"True (<= 305)"| L1["Depth 1 Left: digit_count <= 2.5?<br/>samples=5, value=[1, 4], Gini=0.320"]
    Root -->|"False (> 305)"| R1["Depth 1 Right: digit_count <= 6.0?<br/>samples=5, value=[4, 1], Gini=0.320"]
    L1 -->|"True"| Leaf1["Leaf: [1, 0] -> Legit (100%)<br/>Gini=0.000"]
    L1 -->|"False"| Leaf2["Leaf: [0, 4] -> Phish (100%)<br/>Gini=0.000"]
    R1 -->|"True"| Leaf3["Leaf: [2, 0] -> Legit (100%)<br/>Gini=0.000"]
    R1 -->|"False"| R2["Depth 2 (max_depth=2, min_leaf=2 stops here!)<br/>value=[2, 1] -> Legit (66.7%) / Phish (33.3%)"]
```

### Summary Table: CART Splitting Criteria Compared

| Criterion | Formula | Pure Value | Worst Binary Split | Primary Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **Gini Impurity (`"gini"`)** | $1 - \sum_{c=1}^C p_{i,c}^2$ | `0.0` | `0.5` | Classification default (fast, no `log2`) |
| **Entropy (`"entropy"`)** | $-\sum_{c=1}^C p_{i,c} \log_2(p_{i,c})$ | `0.0` | `1.0` bit | Classification (slightly more balanced trees) |
| **MSE (`"squared_error"`)** | $\frac{1}{m_i}\sum (y^{(j)} - \bar{y}_i)^2$ | `0.0` | $\text{Var}(y)$ | Regression trees (penalizes large residuals) |
| **MAE (`"absolute_error"`)** | $\frac{1}{m_i}\sum |y^{(j)} - \text{med}_i|$ | `0.0` | $\text{MAD}(y)$ | Regression trees robust to heavy outliers |

---

## 4. Regression Trees (`DecisionTreeRegressor`)

Decision Trees also solve **Module IV Regression** (`DecisionTreeRegressor`)! Instead of Gini or Entropy, CART minimizes the **weighted Mean Squared Error (MSE)** across the two child subsets (Géron, Ch. 5, pp. 188–190):

$$J(k, t_k) = \frac{m_{\text{left}}}{m} \text{MSE}_{\text{left}} + \frac{m_{\text{right}}}{m} \text{MSE}_{\text{right}}, \qquad \text{MSE}_{\text{node}} = \frac{1}{m_{\text{node}}} \sum_{i \in \text{node}} \left(\hat{y}_{\text{node}} - y^{(i)}\right)^2$$

where every leaf simply predicts the **arithmetic mean** of target values inside that leaf: $\hat{y}_{\text{node}} = \frac{1}{m_{\text{node}}} \sum_{i \in \text{node}} y^{(i)}$.

#### Quick Hand-Worked MSE Split Check:
Suppose 4 samples sorted by $x$ have targets $y = [10, 12, 28, 32]$:
- **Root mean**: $\bar{y} = \frac{10+12+28+32}{4} = 20.5$. Root MSE $= \frac{(10-20.5)^2 + (12-20.5)^2 + (28-20.5)^2 + (32-20.5)^2}{4} = \mathbf{92.75}$.
- **Split between sample 2 and 3**: Left `[10, 12]` ($\bar{y}_L = 11$, $\text{MSE}_L = \frac{1^2+1^2}{2} = 1.0$), Right `[28, 32]` ($\bar{y}_R = 30$, $\text{MSE}_R = \frac{2^2+2^2}{2} = 4.0$).
- **Weighted Cost**: $J_{\text{MSE}} = \frac{2}{4}(1.0) + \frac{2}{4}(4.0) = \mathbf{2.50}$ (massive MSE drop from `92.75` to `2.50`!).
- **Key Difference from Linear Regression**: A Regression Tree outputs a **staircase (piecewise-constant)** function and **cannot extrapolate** outside the min/max range of training targets!

---

## 5. Regularization Hyperparameters (Pre-Pruning vs. Post-Pruning)

Because Decision Trees are **non-parametric** (they don't fix the number of parameters before training, unlike Linear/Logistic Regression), leaving hyperparameters at defaults allows the tree to grow until every training point is memorized (100% train accuracy, huge overfitting!).

### A. Pre-Pruning Hyperparameters in Scikit-Learn (Géron, Ch. 5, pp. 186–187)
1. **`max_depth`** (default `None`): Maximum tree depth. Most impactful overfitting control! In Case Study 168, `max_depth=4` limits the tree to at most $2^4 = 16$ leaves.
2. **`min_samples_leaf`** (default `1`): Minimum samples required in *every* leaf node. Setting `min_samples_leaf=5` in Case Study 168 prevents tiny noisy 1-row leaves and guarantees leaf probabilities have denominator $\ge 5$ (vital for Soft Voting!).
3. **`min_samples_split`** (default `2`): Minimum samples an internal node must have *before* CART is even allowed to consider splitting it.
4. **`max_leaf_nodes`** (default `None`): Caps total leaf count across the whole tree (grows best-first by impurity reduction).
5. **`max_features`** (default `None`): Max number of features randomly considered at each split (set to $\sqrt{n}$ inside Random Forests to decorrelate trees!).
6. **`min_impurity_decrease`** (default `0.0`): A split only occurs if weighted impurity drops by at least this threshold.

> **Exam Memory Rule**: **Increasing `min_*` hyperparameters OR decreasing `max_*` hyperparameters regularizes the tree more strongly** (reduces variance, increases bias)!

### B. Post-Pruning: Cost-Complexity Pruning (`ccp_alpha`)
Instead of stopping early (*pre-pruning*, which can miss good depth-2 splits—known as the **horizon effect**), **Minimal Cost-Complexity Pruning** grows the full tree first and then recursively prunes back branches that provide tiny impurity reductions relative to extra leaves:
$$R_\alpha(T) = R(T) + \alpha |T|$$
where $R(T)$ is total leaf-weighted impurity and $|T|$ is the number of leaves! Calling `tree.cost_complexity_pruning_path(X_train, y_train)` computes exact effective `ccp_alpha` thresholds so you can cross-validate the best `ccp_alpha`.

---

## 6. Case Study 168 Real Tree Inspection & Two Famous Tree Weaknesses

### 6.1 Tracing Our Actual Saved Tree (`models/phishing_voting_ensemble.joblib`)
Exporting our trained `DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)` on the 800 training URLs gives:
```text
|--- domain_age_days <= 219.50
|   |--- digit_count <= 1.50        -> weights: [25, 0]   class: 0 (0.0% phish)
|   |--- digit_count >  1.50
|   |   |--- url_length <= 111.50
|   |   |   |--- digit_count <= 2.50 -> weights: [6, 7]   class: 1 (53.8% phish)
|   |   |   |--- digit_count >  2.50 -> weights: [4, 334] class: 1 (98.8% phish!)
|   |   |--- url_length >  111.50   -> weights: [7, 0]    class: 0 (0.0% phish — deep promo!)
|--- domain_age_days >  219.50
|   |--- digit_count <= 6.50
|   |   |--- ...
|   |--- digit_count >  6.50
|   |   |--- special_char_count <= 19.50 -> weights: [0, 49] class: 1 (100% phish — compromised!)
|   |   |--- special_char_count >  19.50 -> weights: [39, 0] class: 0 (0.0% phish — UTM deep-link!)
```
Look at the sheer security insight extracted automatically:
1. If a domain is young (`<= 219.5` days) AND has `> 2.5` digits AND isn't a super-long promo (`<= 111.5`), **334 of 338 URLs are phishing (`98.82%`)**!
2. Even on **older domains (`> 219.5` days)**, if `digit_count > 6.5` AND `special_char_count <= 19.5`, it catches **49/49 compromised-domain / IP-like phishing URLs**, while separating out legitimate `> 19.5` special-char UTM marketing links (`[39, 0]`)!
3. And it achieves **`0.9852` Test F1** (`97 TN, 3 FP, 0 FN, 100 TP`) without ANY `StandardScaler`!
4. **Learned Gini Feature Importances (`dt.feature_importances_`)**:
   - `domain_age_days`: **`0.5838`** (58.4% of total impurity reduction!)
   - `digit_count`: **`0.2693`** (26.9%)
   - `special_char_count`: **`0.1132`** (11.3%)
   - `url_length`: **`0.0338`** (3.4%)

#### Live Case Study 168 Decision Trace on Real Test URLs:
- **Test URL #1** (`https://www.chase.com/personal/checking`, `age=4500`, `digits=0`, `special=7`, `len=39`):
  - `domain_age_days (4500) <= 219.5`? **False** $\to$ `digit_count (0) <= 6.5`? **True** $\to$ `digit_count <= 2.5`? **True** $\to$ `domain_age_days > 378.0`? **True** $\to$ Leaf `[252, 0]` $\implies \hat{P}(\text{Phishing}) = \mathbf{0.0000}$!
- **Test URL #5** (`http://chase-verify-account-882.xyz/...`, `age=12`, `digits=9`, `special=14`, `len=71`):
  - `domain_age_days (12) <= 219.5`? **True** $\to$ `digit_count (9) > 1.5`? **True** $\to$ `url_length (71) <= 111.5`? **True** $\to$ `digit_count (9) > 2.5`? **True** $\to$ Leaf `[4, 334]` $\implies \hat{P}(\text{Phishing}) = \frac{334}{338} = \mathbf{0.9882}$!
  - Combined in Soft Voting with `LR = 0.9690` and `KNN = 1.0000`: $\frac{0.9690 + 0.9882 + 1.0000}{3} = \mathbf{0.9857}$ (**98.57%**, matching [app.py](file:///Users/danishshaikh1423/ML%20Case%20Study/app.py) exact output)!

### 6.2 Two Famous Weaknesses of Decision Trees (Géron, Ch. 5, pp. 190–192)
1. **Orthogonal / Axis-Aligned Decision Boundaries**:
   - Every split tests one feature (`x1 <= t`), creating boundaries strictly perpendicular to coordinate axes.
   - If the true class boundary is a **45° diagonal line** ($x_1 + x_2 > 10$), a Decision Tree must approximate it with a jagged **staircase** of dozens of splits, failing to generalize cleanly! (*Fix*: Rotate features via **PCA** first, or ensemble/combine with Logistic Regression!)
2. **High Variance & Structural Instability**:
   - Decision Trees are extraordinarily sensitive to small perturbations in training data! Remove just 2–3 rows (or change `random_state` when two candidate splits tie or `splitter="random"`), and the root split can flip completely, creating a totally different tree!
   - **Solution**: Train hundreds of trees on bootstrap subsets and average them $\implies$ **Random Forests (Module VIII)**, or combine a Decision Tree with stable diverse learners like Logistic Regression & KNN $\implies$ **Case Study 168's Soft Voting Ensemble**!

---

## 7. Full Runnable Scikit-Learn Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import f1_score

df = pd.read_csv("data/phishing_urls.csv")
feature_cols = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X, y = df[feature_cols], df["is_phishing"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 1. Compare Unconstrained vs Regularized Tree (Case Study 168 config)
overfit_dt = DecisionTreeClassifier(random_state=42)
reg_dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)

for label, model in [("Unconstrained DT", overfit_dt), ("Regularized DT (depth=4, leaf=5)", reg_dt)]:
    model.fit(X_train, y_train)
    tr_f1 = f1_score(y_train, model.predict(X_train))
    te_f1 = f1_score(y_test, model.predict(X_test))
    print(f"{label:32s} | Depth={model.get_depth()} | Leaves={model.get_n_leaves():2d} | Train F1={tr_f1:.4f} | Test F1={te_f1:.4f}")

# 2. White-Box Rule Export & Feature Importances
print("\nLearned White-Box Rules:")
print(export_text(reg_dt, feature_names=feature_cols, show_weights=True))

for col, imp in zip(feature_cols, reg_dt.feature_importances_):
    print(f"Feature Importance ({col:18s}): {imp:.4f}")

# 3. Post-Pruning via ccp_alpha sweep
path = overfit_dt.cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas[:-1]
best_alpha, best_f1 = max(
    ((a, f1_score(y_test, DecisionTreeClassifier(ccp_alpha=a, random_state=42).fit(X_train, y_train).predict(X_test)))
     for a in alphas),
    key=lambda pair: pair[1],
)
print(f"\nBest Post-Pruned ccp_alpha={best_alpha:.5f} -> Test F1={best_f1:.4f}")
```

---

## 8. Common Pitfalls & Exam Traps

1. **Unnecessarily Scaling Features for Decision Trees**: Putting `StandardScaler` before `DecisionTreeClassifier` doesn't hurt accuracy, *but* it makes `export_text()` thresholds unreadable (`domain_age_days <= -0.71` instead of `<= 219.50` days!). Skip scaling for pure trees!
2. **Leaving `max_depth=None` Inside Soft Voting**: Unconstrained trees produce `0.0` or `1.0` leaf probabilities on 1-sample outlier leaves, dominating soft probability averages with overconfident noise.
3. **Confusing CART with ID3/C4.5**: Remember: Scikit-Learn implements **CART**, which ONLY produces **binary** splits (`<=` vs `>`) and supports both classification (`Gini`/`Entropy`) and regression (`MSE`/`MAE`).
4. **Assuming Higher `feature_importances_` Means Causal Proof**: In Scikit-Learn, `feature_importances_` measures total weighted impurity reduction across all splits in the tree—if two features are correlated (like `url_length` and `special_char_count`), one might steal almost all importance at Depth 0 while the other looks weak even though it carries similar signal!
5. **Using Decision Trees for Extrapolation in Regression**: A `DecisionTreeRegressor` trained on domain ages `1..9500` will predict the exact same constant leaf value for `age=50,000` as for `age=9,500`—it can NEVER follow a rising linear slope beyond training bounds!

---

## 9. Tough External Examiner Viva Q&As (Module V — Part 2)

### Q1. Why didn't you include `StandardScaler` in `dt_model` in Case Study 168, when both `lr_model` and `knn_model` used `StandardScaler`?
**Answer**: Decision Trees split on single-feature ordinal thresholds (`feature_j <= threshold`). Any strictly monotonic transformation like standardization ($z = (x - \mu)/\sigma$) preserves the exact rank order of all values, so the exact same split index achieves the exact same Gini reduction. Omitting `StandardScaler` keeps our tree thresholds directly interpretable in human units (`domain_age_days <= 219.50`).

### Q2. Write the Gini Impurity and Entropy of a node containing `[4, 334]` samples (from our actual Case Study 168 tree!). Is it pure?
**Answer**: Total $m = 338$, $p_0 = 4/338 = 0.01183$, $p_1 = 334/338 = 0.98817$.
- **Gini**: $G = 1 - (0.01183^2 + 0.98817^2) = 1 - (0.00014 + 0.97647) = \mathbf{0.0234}$ (nearly pure, but not `0.0`!).
- **Entropy**: $H = -(0.01183\log_2 0.01183 + 0.98817\log_2 0.98817) \approx \mathbf{0.0927\text{ bits}}$.
It stopped splitting because our `max_depth=4` and `min_samples_leaf=5` prevented isolating those 4 noisy legitimate URLs (`min_samples_leaf=5` forbids splitting off a 4-sample leaf!).

### Q3. What is the difference between Gini Impurity and Gini Coefficient (used in economics / binary ROC)?
**Answer**: Huge Viva trap! **Gini Impurity** ($1 - \sum p_k^2 \in [0, 1-1/C]$) measures class mixing inside a tree node (`0` = pure). The **Gini Coefficient** in economics / credit scoring (`2 * AUC - 1`) measures inequality or model ranking discrimination! They are completely different metrics sharing Carl Friedrich Gauss/Corrado Gini's name.

### Q4. Explain why finding the globally optimal Decision Tree is NP-Complete, and what consequence CART's greedy shortcut has.
**Answer**: Searching over every combination of features, thresholds, and multi-level tree topologies grows exponentially with dataset size and dimensionality ($O(\exp(m))$), making exact global optimization NP-Complete. CART solves this by optimizing greedily one level at a time ($O(n \cdot m \log_2 m)$). The consequence is that CART can miss a globally superior tree if an XOR-like pattern requires a seemingly unhelpful depth-0 split to reveal pure leaves at depth 1.

### Q5. How does `DecisionTreeClassifier` handle a categorical feature like `tld = {'.com', '.xyz', '.top'}` in Scikit-Learn?
**Answer**: Unlike R's `rpart` or LightGBM (which can natively partition subsets of categories), Scikit-Learn's CART implementation requires **numerical arrays**. So you must One-Hot Encode (`OneHotEncoder`) low-cardinality categories first—creating binary `{0, 1}` columns that CART splits via `tld_.xyz <= 0.5`. (Warning: One-hot encoding a high-cardinality column can bias shallow trees because each binary split only isolates 1 category at a time!)

### Q6. Explain why `min_samples_leaf=5` specifically improves a *Soft Voting* ensemble (`VotingClassifier(voting="soft")`).
**Answer**: In Soft Voting, classifiers vote with their continuous probability estimates (`predict_proba`). With `min_samples_leaf=1`, small overfitted leaves contain `[1, 0]` or `[0, 1]`, emitting extreme `0.00` or `1.00` probabilities even on borderline outliers—which skews the ensemble average! Enforcing `min_samples_leaf=5` forces every leaf probability denominator to be $\ge 5$, acting as natural probability smoothing/regularization.

### Q7. How does `max_depth` differ from `max_leaf_nodes` during tree growth?
**Answer**: `max_depth` caps tree height uniformly (a depth-4 binary tree can have up to $2^4 = 16$ balanced leaves). `max_leaf_nodes` caps total leaves directly and switches Scikit-Learn's builder to **best-first expansion** (always expanding whichever leaf yields the largest impurity drop, even if one branch goes 6 levels deep while another stops at depth 1!).

### Q8. What is the "horizon effect" of pre-pruning, and how does `ccp_alpha` solve it?
**Answer**: Pre-pruning (like `min_impurity_decrease`) stops splitting immediately if the *single next split* looks weak—potentially missing a strong XOR interaction that only pays off one level deeper! **Cost-Complexity Post-Pruning (`ccp_alpha`)** avoids this by growing a deep tree first so multi-level interactions are discovered, then pruning weak subtrees from bottom up when $\Delta R < \alpha \cdot \Delta |T|$.

### Q9. If you duplicate one feature column (`X_dup = [X, X[:, 0]]`), what happens to `DecisionTreeClassifier`'s accuracy and `feature_importances_`?
**Answer**: Prediction accuracy stays identical (a tree can only use one copy per split), **but `feature_importances_` gets split/diluted unpredictably** between the original column and its duplicate depending on random tie-breaking! That's a classic reason why collinearity makes tree feature importances misleading unless you use **Permutation Importance** (`permutation_importance` on a held-out set).

### Q10. Why does a single Decision Tree suffer from high variance, and how do Random Forests fix it without increasing bias?
**Answer**: Because greedy recursive splits depend heavily on the top few thresholds—removing 5% of rows can flip the root split and reshape the whole tree. Random Forests (Module VIII, Géron Ch. 6) train hundreds of deep, low-bias trees on **bootstrap samples** (`Bagging`) while restricting each split to a random subset of `max_features` ($\sqrt{n}$), **decorrelating** individual trees so averaging cancels out their variance!
