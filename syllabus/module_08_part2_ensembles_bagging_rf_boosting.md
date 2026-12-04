# Module VIII (Part 2): Ensemble Learning — Voting, Bagging, Random Forests, Boosting & Stacking

> **Syllabus Alignment**: *Module VIII — Dimensionality Reduction & Ensembles: Voting Classifiers, Bagging & Pasting, Out-of-Bag Evaluation, Random Forests, Extra-Trees, Boosting (AdaBoost, Gradient Boosting, HistGBM/XGBoost/LightGBM), and Stacking.*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (2025), **Chapter 6: Ensemble Learning and Random Forests** (pp. 195–219).  
> **Case Study Link**: *Case Study 168 — Soft Voting Ensemble (`LogisticRegression` + `DecisionTreeClassifier` + `KNeighborsClassifier`) for Phishing URL Detection*.

---

## Learning Objectives (0-to-100 Roadmap)
By the end of this guide, you will be able to:
1. **Level 0 (Intuition)**: Explain the *Wisdom of the Crowd* and visualize the architectural difference between parallel ensembles (Voting, Bagging, Random Forests), sequential ensembles (AdaBoost, Gradient Boosting), and meta-learners (Stacking).
2. **Level 50 (Mechanics & Math)**: Prove the binomial crowd theorem, trace Hard vs. Soft Voting on real Case Study 168 test URLs, derive the **63.2% / 36.8% bootstrap OOB math** ($1 - e^{-1}$), calculate AdaBoost sample weights by hand, and execute a multi-step Gradient Boosting residual walkthrough.
3. **Level 100 (Engineering & Viva Defense)**: Diagnose Bias vs. Variance effects across every ensemble family, avoid MDI feature-importance traps using `permutation_importance`, benchmark Random Forest / Extra-Trees / HistGBM / Stacking against Case Study 168's Soft Voting Ensemble, and defend every design choice to an external examiner.

---

## 1. The Wisdom of the Crowd (Binomial Proof & Diversity Rule)

Suppose you pose a complex question to 1,000 random pedestrians—how many jellybeans are in a glass jar?—and average their answers. Almost no single individual guesses accurately, yet the **crowd average** routinely beats even trained experts! In Machine Learning, aggregating predictions from multiple predictors (**an Ensemble**) harnesses this exact statistical effect.

```text
  PARALLELS (Cut Variance)                SEQUENTIAL (Cut Bias)               TWO-STAGE (Meta-Learn)
  ========================                =====================               ======================
  [Data] -> Model 1 --\                   [Data] -> Tree 1 (r1)               [Data] -> Base Models (OOF)
         -> Model 2 ---> Vote/Avg                     | residuals                          |
         -> Model 3 --/                           Tree 2 (r2) -> ...          [Meta-Model] -> Final Pred
```

### Exact Binomial Proof (Why Weak Learners Become Near-Perfect!)
Suppose you build an ensemble of $n$ **completely independent** binary classifiers, each having accuracy $p = 0.51$ (barely better than flipping a fair coin!). If they vote by simple majority (requiring at least $k_{\min} = \lfloor n/2 \rfloor + 1$ correct votes), the probability that the ensemble predicts correctly follows the **Binomial distribution**:

$$P(\text{Ensemble Correct}) = \sum_{k = \lfloor n/2 \rfloor + 1}^{n} \binom{n}{k} p^k (1 - p)^{n - k}$$

Look at how quickly the Law of Large Numbers turns weak coin-flippers into an oracle:

| Number of Independent Classifiers ($n$) | Individual Accuracy $p = 51\%$ | Individual Accuracy $p = 55\%$ |
| :---: | :---: | :---: |
| **$n = 10$** (`maj >= 6`) | $40.18\%$ *(even-tie rule hurts slightly!)* | $50.44\%$ |
| **$n = 100$** (`maj >= 51`) | $54.01\%$ | $81.73\%$ |
| **$n = 1{,}000$** (`maj >= 501`) | **$72.61\%$** | **$99.92\%$** |
| **$n = 10{,}000$** (`maj >= 5001`) | **$97.67\%$** | **$> 99.9999\%$** |

### The Catch: Independence & Diversity Are Mandatory!
In real life, training 1,000 classifiers on the **same dataset** does *not* produce independent errors—they make correlated mistakes!
- Combining 3 identical `LogisticRegression` models gives **0% improvement**.
- **Rule of Ensemble Diversity**: Maximize accuracy by combining **very different model families** (Voting / Stacking) OR training the **same model family on perturbed data/features** (Bagging / Random Forests).

---

## 2. Voting Classifiers: Hard vs. Soft Voting (Case Study 168 Core!)

A `VotingClassifier` trains distinct algorithm families on the **same full training set** and aggregates their predictions.

### A. Hard Voting (`voting="hard"`)
Each classifier $j \in \{1, \dots, M\}$ casts a discrete class prediction $\hat{y}_j \in \{0, 1\}$, and the majority wins:
$$\hat{y}_{\text{hard}} = \text{mode}\left\{\hat{y}_1(\mathbf{x}), \, \hat{y}_2(\mathbf{x}), \, \dots, \, \hat{y}_M(\mathbf{x})\right\}$$
- **Flaw**: Confidence is discarded! A shaky coin-flip vote (`P = 0.508`) carries the exact same weight as an ironclad `P = 1.000`.

### B. Soft Voting (`voting="soft"`)
Each classifier outputs a calibrated class probability vector $\mathbf{p}_j(\mathbf{x})$ via `.predict_proba()`. The ensemble computes the (optionally weighted) mean probability and picks the highest-probability class:
$$P_{\text{soft}}(y = c \mid \mathbf{x}) = \frac{1}{\sum_{j=1}^M w_j} \sum_{j=1}^M w_j \, P_j(y = c \mid \mathbf{x}), \qquad \hat{y}_{\text{soft}} = \arg\max_c \, P_{\text{soft}}(y = c \mid \mathbf{x})$$

> **Critical Implementation Traps for Soft Voting**:
> 1. **Every base estimator MUST implement `.predict_proba()`**! For example, `SVC()` sets `probability=False` by default—to include `SVC` in soft voting you must set `SVC(probability=True)` (which enables Platt scaling via internal 5-fold cross-validation).
> 2. **Watch out for uncalibrated `0.0/1.0` bullying!** An unconstrained Decision Tree (`max_depth=None`) puts `1` training point in a leaf and outputs extreme `1.00` or `0.00` probabilities. That's why Case Study 168 regularizes `DecisionTreeClassifier(max_depth=4, min_samples_leaf=5)`—forcing at least 5 URLs per leaf for smooth, honest probabilities!

---

### Real Case Study 168 Worked Examples (Verified Against `models/phishing_voting_ensemble.joblib`!)
In Case Study 168, our ensemble combines three maximally diverse model families:
1. **`lr`**: `make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))` *(global linear log-odds boundary)*
2. **`dt`**: `DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)` *(non-linear axis-aligned threshold rules)*
3. **`knn`**: `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))` *(local standardized Euclidean neighborhood voting)*

Look at two **actual test-set URLs from `data/phishing_urls.csv`** where **Hard Voting FAILS** and **Soft Voting WINS**:

#### Example 1 — Test Row `#683`: `https://www.axisbank.com/accounts/overview/article-2020` *(True Label = `0`, Legitimate!)*
- Features: `url_length=55`, `digit_count=4`, `special_char_count=9`, `domain_age_days=212` (a legitimate newer banking article URL).
- Individual `P(Phishing)` outputs:
  - `LogisticRegression`: **`0.5081`** $\implies$ Discrete vote = `1` *(barely above 0.50!)*
  - `DecisionTreeClassifier`: **`0.9882`** $\implies$ Discrete vote = `1` *(triggered by `domain_age_days <= 220` branch)*
  - `KNeighborsClassifier (k=7)`: **`0.0000`** $\implies$ Discrete vote = `0` *(all 7 nearest neighbors in 4D scaled space are legitimate!)*
- **Hard Voting Verdict**: `1, 1, 0` $\implies$ **2 votes to 1 = Phishing (`1`) $\implies$ FALSE POSITIVE (WRONG!)**.
- **Soft Voting Verdict**:
  $$P_{\text{soft}}(\text{Phishing}) = \frac{0.5081 + 0.9882 + 0.0000}{3} = \mathbf{0.4987} < 0.50 \implies \textbf{Legitimate (0) — CORRECT!}$$

#### Example 2 — Test Row `#972`: `https://www.fidelity.com/?page=1` *(True Label = `0`, Legitimate!)*
- Features: `url_length=32`, `digit_count=1`, `special_char_count=8`, `domain_age_days=119`.
- Individual `P(Phishing)` outputs: `LR = 0.5265` (`1`), `DT = 0.0000` (`0`), `KNN = 0.7143` (`1`).
- **Hard Voting Verdict**: `1, 0, 1` $\implies$ **Phishing (`1`) — WRONG!**
- **Soft Voting Verdict**: $\frac{0.5265 + 0.0000 + 0.7143}{3} = \mathbf{0.4136} < 0.50 \implies \textbf{Legitimate (0) — CORRECT!}$

#### Example 3 — Compromised Aged-Domain Phish (`#584`) & Benchmark Table
On test row `#584` (a compromised 2,269-day-old domain hosting `wellsfargo-billing-alert-9781.info`), `LogisticRegression` misses it (`0.3778` $\to$ `0`), while `DecisionTree` (`1.0000`) and `KNN` (`0.5714`) rescue the Soft Voting score to **`0.6498` $\implies$ Phishing (`1`)**!

| Model (200 Holdout URLs, 80/20 Stratified Split) | 5-Fold CV F1 (Train) | Test Accuracy | Test Precision | Test Recall | **Test F1** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble (`LR + DT + KNN`)** | `0.9863` | `0.9900` | `0.9804` | **`1.0000`** | **`0.9901`** |
| **KNN (`k=7`, scaled)** | `0.9926` | `0.9900` | `0.9804` | `1.0000` | `0.9901` |
| **Decision Tree (`max_depth=4`)** | `0.9692` | `0.9850` | `0.9709` | `1.0000` | `0.9852` |
| **Logistic Regression (scaled)** | `0.9671` | `0.9400` | `0.9000` | `0.9900` | `0.9429` |

```python
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

voting_clf = VotingClassifier(
    estimators=[
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))),
        ("dt", DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))),
    ],
    voting="soft",  # Switch to "hard" for discrete majority vote
)
```

---

## 3. Bagging & Pasting ("Same Algorithm, Different Random Subsets")

Instead of mixing 3 *different* algorithms, what if you train **500 clones of the SAME high-variance algorithm** (like unpruned Decision Trees), each on a **different random subset** of the training set?

- **Bagging (*Bootstrap Aggregating*, `bootstrap=True`)**: Sampling $m$ rows **WITH replacement** (pulling a marble from a bag, writing down its ID, and putting it back before the next pull). Some rows appear 2–4 times in a tree's bootstrap sample; others are omitted.
- **Pasting (`bootstrap=False`)**: Sampling **WITHOUT replacement**.

### Derivation of the Famous **63.2% / 36.8%** Bootstrap Rule!
Suppose your training dataset has $m$ unique rows, and you build one bootstrap sample of size $m$ by drawing uniformly with replacement:
1. On any single random draw, the probability of picking a specific row $i$ is $\frac{1}{m}$, so the probability of **NOT picking** row $i$ is:
   $$1 - \frac{1}{m}$$
2. Because all $m$ draws are independent, the probability that row $i$ is **completely skipped across ALL $m$ draws** is:
   $$P(\text{row } i \text{ omitted}) = \left(1 - \frac{1}{m}\right)^m$$
3. Take the calculus limit as $m \to \infty$ (using $\lim_{m \to \infty} \left(1 + \frac{x}{m}\right)^m = e^x$ with $x = -1$):
   $$\lim_{m \to \infty} \left(1 - \frac{1}{m}\right)^m = e^{-1} \approx \mathbf{0.36788} \approx \mathbf{36.8\%}$$
4. Therefore, the expected fraction of **unique rows included** (in-bag) per bootstrap sample is:
   $$P(\text{row } i \text{ selected at least once}) = 1 - \left(1 - \frac{1}{m}\right)^m \xrightarrow{m \to \infty} 1 - e^{-1} \approx \mathbf{0.63212} \approx \mathbf{63.2\%}$$

Look how rapidly this converges even on small datasets like Case Study 168 (`m = 800` training rows):
- $m = 10$: OOB = `34.87%`, In-bag = `65.13%`
- $m = 100$: OOB = `36.60%`, In-bag = `63.40%`
- $m = 800$: OOB $\approx$ `36.76%`, In-bag $\approx$ `63.24%`
- $m \to \infty$: OOB = **`36.79%`**, In-bag = **`63.21%`**

### Out-of-Bag (OOB) Evaluation (`oob_score=True`)
Because each tree never saw its own **~36.8% Out-of-Bag (OOB) instances**, you can evaluate tree $j$ exclusively on the rows *it* omitted, and average each instance's predictions across the ~37% of trees that never trained on it!

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

bag_clf = BaggingClassifier(
    DecisionTreeClassifier(random_state=42),
    n_estimators=500,
    max_samples=1.0,    # Draw m rows with replacement (bootstrap=True default)
    oob_score=True,     # Compute free unbiased validation accuracy on the ~36.8% OOB rows
    n_jobs=-1,          # Train all 500 trees in parallel across CPU cores!
    random_state=42,
)
bag_clf.fit(X_train, y_train)
print("OOB Validation Score:", bag_clf.oob_score_)
print("First 3 OOB probabilities:\n", bag_clf.oob_decision_function_[:3])
```

### Random Patches & Random Subspaces
`BaggingClassifier` can also sample **columns (features)** randomly via `max_features` and `bootstrap_features`:
- **Random Patches**: Sampling *both* training rows (`max_samples < 1.0`) and features (`max_features < 1.0`) — great for ultra-high-dimensional datasets like images!
- **Random Subspaces**: Keeping all rows (`bootstrap=False, max_samples=1.0`) while sampling only features (`bootstrap_features=True, max_features < 1.0`).

### Bias-Variance Effect of Bagging
- **Bias**: Roughly equal (or slightly higher if bootstrapping reduces effective unique rows) compared to a single unpruned tree.
- **Variance**: **Drops dramatically** ($\text{Var}(\bar{X}) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$, shrinking the $\frac{1-\rho}{B}$ term toward 0 as $B$ trees grow!). The ensemble generalizes far better than any single tree, while remaining **100% parallelizable** across CPU cores.

---

## 4. Random Forests, Extra-Trees & Feature Importance

### Random Forest (`RandomForestClassifier` / `RandomForestRegressor`)
A **Random Forest** IS Bagging applied to Decision Trees (`bootstrap=True`), **plus one extra trick to force tree diversity**:
- Standard Bagged Trees search **all $n$ features** at every split node.
- **The Dominant-Feature Trap**: If one strong predictor exists (like `domain_age_days`), *almost every bagged tree* chooses `domain_age_days` at the root and top splits—making all 500 trees heavily correlated ($\rho$ stays high, capping variance reduction!).
- **The Random Forest Fix**: At **each split node**, the tree is only permitted to inspect a random subset of **`max_features`** features (default `max_features="sqrt"` $\implies \sqrt{n}$ features for classification, e.g., $\sqrt{4} = 2$ features in Case Study 168!).
- **Result**: Trees are forced to explore `url_length`, `digit_count`, and `special_char_count` at top splits, **decorrelating the trees** (slashing $\rho$) in exchange for a tiny bump in individual tree bias—yielding dramatically lower overall generalization error!

### Extra-Trees (`ExtraTreesClassifier` — *Extremely Randomized Trees*)
Takes randomness one step further:
1. Samples a random subset of `max_features` at each node, AND
2. Instead of searching every possible split threshold for the best Gini reduction, picks **random candidate thresholds** for each feature and chooses the best among those random cuts!
- **Trade-off**: Trains **much faster** (finding optimal split thresholds is the slowest step in CART!), trades slightly higher bias for even lower variance.

### Feature Importance (`rf.feature_importances_`) vs. Permutation Importance (Real Case Study 168 Results!)
Random Forests compute **Mean Decrease in Impurity (MDI)** automatically: for every split on feature $j$, weight the Gini reduction $\Delta I$ by the fraction of training samples reaching that node, average across all trees, and normalize so importances sum to `1.0`.

> **Two Classic Examiner Pitfalls on `feature_importances_` (MDI)**:
> 1. **High-cardinality bias**: Continuous or many-category features offer hundreds of candidate thresholds and look systematically inflated—even pure random integer IDs steal high MDI!
> 2. **Collinear credit splitting**: Correlated features like `url_length` and `special_char_count` split credit between them.  
> **Real Case Study 168 Proof (`RandomForestClassifier(n_estimators=200)` on `phishing_urls.csv`)**:
> - **MDI (`feature_importances_`)**: `digit_count = 0.3238`, `domain_age_days = 0.2966`, `special_char_count = 0.2774`, `url_length = 0.1022`.
> - **Permutation Importance (`permutation_importance` on `X_test`, Test F1 drop)**: `digit_count = 0.2578`, `special_char_count = 0.2544`, `domain_age_days = 0.0437`, `url_length = 0.0156`! Notice `domain_age_days` looks #2 by training MDI (`0.2966`), yet shuffling it at test time only drops F1 by `0.0437` because `digit_count` and `special_char_count` strongly compensate—whereas destroying either `digit_count` or `special_char_count` crashes F1 by ~25 percentage points!

---

## 5. Boosting: Sequential Error Correction

Where Bagging builds deep, low-bias trees **in parallel** to crush **Variance**, **Boosting** trains shallow, constrained weak learners **sequentially (one after another)** where each new model repairs its predecessors' mistakes—crushing **Bias**! *(Drawback: sequential dependency means trees cannot be trained across iterations in parallel, though split evaluation inside each tree is parallelized.)*

---

### A. AdaBoost (Adaptive Boosting — Freund & Schapire, 1997)
How does a new weak learner (typically a **Decision Stump**, `max_depth=1`) focus on hard mistakes? **By reweighting training instances!**

#### Exact Algorithm Equations (Géron Ch. 6, Eqs. 6-1 to 6-3, pp. 208–210)
Start with equal weights for all $m$ instances: $w^{(i)} = \frac{1}{m}$. For iteration $j = 1, 2, \dots, M$:
1. **Train weak learner $j$** using current sample weights $w^{(i)}$ and compute its **weighted error rate** (Eq. 6-1):
   $$r_j = \frac{\sum_{\substack{i=1 \\ \hat{y}_j^{(i)} \ne y^{(i)}}}^{m} w^{(i)}}{\sum_{i=1}^{m} w^{(i)}}$$
2. **Compute predictor $j$'s voting weight $\alpha_j$** (Eq. 6-2, where $\eta$ is `learning_rate`):
   $$\alpha_j = \eta \ln\left(\frac{1 - r_j}{r_j}\right)$$
   - Accurate predictor ($r_j \ll 0.5$) $\implies$ large positive $\alpha_j$.
   - Random guessing ($r_j = 0.5$) $\implies \ln(1) = 0$ (zero vote!).
   - Worse than coin flip ($r_j > 0.5$) $\implies$ negative $\alpha_j$ (flips its vote!).
3. **Update instance weights** (Eq. 6-3): boost misclassified rows exponentially!
   $$w^{(i)} \leftarrow \begin{cases} w^{(i)} & \text{if } \hat{y}_j^{(i)} = y^{(i)} \text{ (correct)} \\ w^{(i)} \exp(\alpha_j) & \text{if } \hat{y}_j^{(i)} \ne y^{(i)} \text{ (wrong!)} \end{cases}$$
4. **Normalize weights** so $\sum_{i=1}^m w^{(i)} = 1$, then train predictor $j+1$!
5. **Final Prediction**: Weighted vote $\hat{y}(\mathbf{x}) = \arg\max_k \sum_{j: \hat{y}_j(\mathbf{x}) = k} \alpha_j$. *(Scikit-Learn uses **SAMME** for multiclass classification).*

#### Hand-Worked 4-Sample AdaBoost Weight Update
Suppose $m = 4$ URLs start with equal weights $\mathbf{w} = [0.25, 0.25, 0.25, 0.25]$ and $\eta = 1.0$.
- Stump 1 correctly classifies URLs #1, #2, #4, and **misclassifies ONLY URL #3**.
- **Step 1 (Weighted error)**: $r_1 = w^{(3)} = 0.25$.
- **Step 2 (Stump voting weight)**:
  $$\alpha_1 = 1.0 \cdot \ln\left(\frac{1 - 0.25}{0.25}\right) = \ln(3) \approx \mathbf{1.0986}$$
- **Step 3 (Update weights)**: Boost factor for URL #3 is $\exp(\alpha_1) = e^{\ln 3} = \mathbf{3.0}$!
  - Unnormalized weights: $[0.25, \; 0.25, \; 0.25 \times 3.0, \; 0.25] = [0.25, \; 0.25, \; 0.75, \; 0.25]$. Sum $= 1.50$.
- **Step 4 (Normalize)**: Divide by $1.50$:
  $$\mathbf{w}^{(\text{next})} = \left[\frac{0.25}{1.50}, \; \frac{0.25}{1.50}, \; \frac{0.75}{1.50}, \; \frac{0.25}{1.50}\right] = \left[\mathbf{0.1667}, \; \mathbf{0.1667}, \; \mathbf{0.5000}, \; \mathbf{0.1667}\right]$$
  URL #3 now commands **50% of the entire dataset's loss budget**, forcing Stump 2 to prioritize getting URL #3 right!

---

### B. Gradient Boosting ("Fit Sequentially to Residual Errors!")
Instead of tweaking sample weights like AdaBoost, **Gradient Boosting** treats boosting as **Functional Gradient Descent** in prediction space:
- Start with a constant baseline prediction $F_0(\mathbf{x}) = \bar{y}$ (for squared error).
- At each step $m$, compute the **pseudo-residuals** (negative gradient of the loss $L(y, F(\mathbf{x}))$ with respect to current ensemble prediction $F_{m-1}(\mathbf{x})$):
  $$r_{i, m} = -\left[\frac{\partial L(y^{(i)}, F(\mathbf{x}^{(i)}))}{\partial F(\mathbf{x}^{(i)})}\right]_{F = F_{m-1}}$$
  For **Mean Squared Error** $L = \frac{1}{2}(y - F(\mathbf{x}))^2$, the negative gradient is literally the **residual error** $r_{i, m} = y^{(i)} - F_{m-1}(\mathbf{x}^{(i)})$! *(For binary classification Log Loss, the negative gradient is $y^{(i)} - \hat{p}^{(i)}$—the probability residual!)*
- Fit a shallow tree $h_m(\mathbf{x})$ directly to predict $r_{i, m}$, and update with **Shrinkage (`learning_rate` $\eta$)**:
  $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, h_m(\mathbf{x})$$

#### Complete 3-Step Hand-Worked Numerical Walkthrough
Suppose 4 points have input $x = [1, 2, 3, 4]$ and true targets $y = [10, 20, 60, 70]$, using depth-1 stumps (`max_depth=1`) and shrinkage $\eta = 0.8$:

| Step | Ensemble Predictions $F_m(x)$ | Residuals $r = y - F_m(x)$ | Next Stump Split & Leaf Values $h_{m+1}(x)$ | MSE $\frac{1}{4}\sum r_i^2$ |
| :---: | :--- | :--- | :--- | :---: |
| **Step 0** *(Mean)* | `[40.0, 40.0, 40.0, 40.0]` | `[-30.0, -20.0, +20.0, +30.0]` | Split $x \le 2.5$: Left `mean(-30,-20) = -25`, Right `mean(20,30) = +25` | **`650.000`** |
| **Step 1** *($F_0 + 0.8 h_1$)* | `[20.0, 20.0, 60.0, 60.0]` | `[-10.0, 0.0, 0.0, +10.0]` | Split $x \le 1.5$: Left `-10`, Right `mean(0,0,10) = +3.333` | **`50.000`** |
| **Step 2** *($F_1 + 0.8 h_2$)* | `[12.0, 22.667, 62.667, 62.667]` | `[-2.0, -2.667, -2.667, +7.333]` | Split $x \le 3.5$: Left `-2.444`, Right `+7.333` | **`18.000`** |
| **Step 3** *($F_2 + 0.8 h_3$)* | `[10.044, 20.711, 60.711, 68.533]` | `[-0.044, -0.711, -0.711, +1.467]` | *(Approaching exact target `y`!)* | **`0.791`** |

Notice **three crucial regularization hyperparameters** from Géron Ch. 6 (pp. 211–214):
1. **`learning_rate` (Shrinkage, $\eta \in (0, 1]$)**: Small $\eta$ (e.g., `0.05`–`0.1`) takes tiny cautious steps and requires more trees (`n_estimators`), **but generalizes dramatically better**!
2. **Early Stopping (`n_iter_no_change=10`)**: Automatically halts training once validation loss fails to improve for `10` consecutive trees—preventing overfitting when `n_estimators` is set high!
3. **Stochastic Gradient Boosting (`subsample=0.25`–`0.8`)**: Trains each tree on a random fraction of rows without replacement—trades slightly higher bias for lower variance and faster training.

---

### C. Modern Tabular Kings: `HistGradientBoosting`, XGBoost, LightGBM & CatBoost
Standard `GradientBoostingClassifier` sorts every continuous feature across all $m$ rows at every split ($O(n \cdot m \log m)$)—too slow for 1,000,000 rows!
1. **Scikit-Learn `HistGradientBoostingClassifier`** (inspired by LightGBM, Géron Ch. 6, pp. 214–215):
   - Pre-bins continuous features into **`max_bins=255`** integer buckets!
   - Eliminates per-split sorting, slashes complexity to **$O(b \cdot m)$** (hundreds of times faster on large $m$!), **natively supports missing values (`NaN`)** without needing `SimpleImputer`, and natively handles categorical columns!
2. **XGBoost (`xgboost`)**: Adds explicit $L_1$/$L_2$ leaf weight regularization and uses **second-order Taylor expansion (gradients + Hessians)** for split gain & optimal leaf weights.
3. **LightGBM (`lightgbm`)**: Histogram-based + grows trees **leaf-wise** (best-first split reducing loss fastest) rather than level-wise + GOSS/EFB speedups.
4. **CatBoost (`catboost`)**: Builds **oblivious (symmetric) trees** (every node at the same depth uses the exact same feature/threshold!) + **ordered target statistics** to encode categorical columns without target leakage.

```python
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

ada_clf = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, learning_rate=0.5, random_state=42)
rf_clf = RandomForestClassifier(n_estimators=200, max_features="sqrt", oob_score=True, n_jobs=-1, random_state=42)
hgb_clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_bins=255, early_stopping=True, random_state=42)
```

---

## 6. Stacking (Stacked Generalization — Wolpert, 1992)

Why settle for a dumb fixed rule (`mean()` in Soft Voting) to aggregate base models? **Train a model to aggregate your models!**

### How `StackingClassifier` Prevents Meta-Learner Data Leakage (2 Stages!)
If you trained the meta-learner (**blender**) directly on base models' *in-sample* predictions on `X_train`, an overfitted tree would look 100% accurate and steal weight `1.0`! Instead:
1. **Stage 1 (Out-of-Fold Cross-Validation Predictions)**:
   - Split `X_train` into $K$ folds (`cv=5`). For each fold, train every base model on the other $K-1$ folds and predict probabilities on the held-out fold!
   - Every training row now has **clean out-of-fold predictions** $[p_{\text{LR}}^{(i)}, \, p_{\text{DT}}^{(i)}, \, p_{\text{KNN}}^{(i)}]$ forming an $m \times M$ meta-feature matrix.
2. **Stage 2 (Train Meta-Learner + Refit Base Models)**:
   - Fit the **`final_estimator`** (default `LogisticRegression()`, or `RandomForestClassifier`) on the clean out-of-fold meta-features vs. `y_train`.
   - Finally, **refit** all base estimators on 100% of `X_train` for maximum test performance!

```python
from sklearn.ensemble import StackingClassifier

stack_clf = StackingClassifier(
    estimators=[
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))),
        ("dt", DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)),
        ("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))),
    ],
    final_estimator=LogisticRegression(random_state=42),
    cv=5,
)
```

### Real Case Study 168 Head-to-Head Ensemble Benchmark!
Running these exact ensembles on `data/phishing_urls.csv` (800 train / 200 stratified test) demonstrates textbook theory in action:
- **`Soft Voting (LR+DT+KNN)`**: 5-Fold CV F1 = `0.9863`, **Test F1 = `0.9901`**
- **`Stacking (LR+DT+KNN -> LR)`**: 5-Fold CV F1 = `0.9900`, **Test F1 = `0.9950`** *(learned meta-weights downweight noisy LR votes!)*
- **`RandomForestClassifier (200)`**: 5-Fold CV F1 = `0.9950`, **Test F1 = `0.9950`**
- **`ExtraTreesClassifier (200)`**: 5-Fold CV F1 = `0.9963`, **Test F1 = `1.0000`**
- **`HistGradientBoostingClassifier`**: 5-Fold CV F1 = `0.9937`, **Test F1 = `1.0000`**

*(Why did Case Study 168 still showcase `VotingClassifier`? Because the case study problem statement explicitly asks to combine `LogisticRegression`, `DecisionTreeClassifier`, and `KNeighborsClassifier` in a soft voting ensemble so students see linear, tree, and instance-based models vote transparently in `app.py`!)*

---

## 7. Master Comparison: Bagging vs. Boosting vs. Voting vs. Stacking

| Dimension | Voting (`VotingClassifier`) | Bagging / Random Forest | Boosting (AdaBoost / GBM / XGBoost) | Stacking (`StackingClassifier`) |
| :--- | :--- | :--- | :--- | :--- |
| **Base Learners** | **Heterogeneous** (different families: LR, DT, KNN) | **Homogeneous** (deep, unpruned trees) | **Homogeneous** (shallow weak trees / stumps) | **Heterogeneous** (diverse families) |
| **Training Order** | **Parallel** | **Parallel** | **Sequential** (each fixes previous errors) | Base parallel + Meta sequential |
| **How Combined** | Majority vote / Mean probability | Equal vote / Mean probability | **Weighted** sum ($\alpha_j$ or $\eta h_m$) | **Learned Meta-Model** on OOB/CV outputs |
| **Primary Effect** | Blends inductive biases; stabilizes | **Slashes Variance** (fights overfitting) | **Slashes Bias** (boosts capacity) | Optimally weights heterogeneous predictors |
| **Overfitting with Too Many Estimators?** | N/A (fixed small $M$) | **No!** Adding trees stabilizes variance | **Yes!** Must use shrinkage $\eta$ & early stopping | Possible if meta-learner is too complex |

---

## 8. Module VIII (Part 2) Examiner Viva Questions & Model Answers

1. **Q: Prove why a majority vote of 1,000 weak classifiers beats a single classifier—and name the hidden assumption.**  
   *A*: By the Binomial theorem, 1,000 independent 55%-accurate classifiers achieve $99.92\%$ majority accuracy. The hidden assumption is **statistical independence of errors**—if all classifiers make the same errors, voting gives zero benefit.
2. **Q: Why did Case Study 168 choose Soft Voting over Hard Voting?**  
   *A*: Hard voting throws away prediction confidence. On real Case Study 168 test row `#683` (`axisbank.com`), LR (`0.5081`) and DT (`0.9882`) voted `1` while KNN was `0.0000` sure it was legitimate—Hard Voting falsely flagged it (`1`), whereas Soft Voting averaged `0.4987` and got `0` right!
3. **Q: Derive why Out-of-Bag (OOB) evaluation sees ~36.8% of the data per tree.**  
   *A*: Sampling $m$ rows with replacement gives probability $(1 - 1/m)^m$ that row $i$ is never selected; as $m \to \infty$, $(1 - 1/m)^m \to e^{-1} \approx 36.8\%$, leaving $1 - e^{-1} \approx 63.2\%$ unique rows in-bag.
4. **Q: What single algorithmic change separates Random Forests from standard Bagging of Decision Trees?**  
   *A*: At every node split, Random Forest considers only a random subset of `max_features` ($\sqrt{n}$ for classification) instead of all $n$ features—decorrelating trees so one strong feature like `domain_age_days` doesn't dictate every root split.
5. **Q: Why does `ExtraTreesClassifier` train faster than `RandomForestClassifier`?**  
   *A*: Extra-Trees skips the expensive optimal threshold search at each split and evaluates random thresholds per candidate feature instead.
6. **Q: Why can `RandomForest.feature_importances_` mislead you?**  
   *A*: Mean Decrease in Impurity (MDI) systematically inflates importance for high-cardinality continuous/ID features and splits credit across correlated features; `permutation_importance()` on a validation set avoids this bias (as shown in Case Study 168 where `domain_age_days` had `0.2966` MDI vs. only `0.0437` F1 permutation drop!).
7. **Q: Explain the exact difference between how AdaBoost and Gradient Boosting learn sequentially.**  
   *A*: AdaBoost **updates training instance weights** (multiplying misclassified rows by $e^{\alpha_j}$); Gradient Boosting **keeps instance weights fixed and fits each new tree to the negative gradient (residuals $y - \hat{y}$) of the previous ensemble**.
8. **Q: Why does `HistGradientBoostingClassifier` dramatically outperform standard `GradientBoostingClassifier` on large datasets?**  
   *A*: It bins continuous features into `max_bins=255` integer buckets upfront, replacing $O(n \cdot m \log m)$ sorting per split with $O(b \cdot m)$ histogram scans and natively handling `NaN` missing values.
9. **Q: Why can Bagging/Random Forest safely add 2,000 trees without overfitting, while Gradient Boosting can overfit?**  
   *A*: Bagged trees are identically distributed estimators averaged together—increasing $B$ only shrinks the $\frac{1-\rho}{B}\sigma^2$ variance term toward a floor. Boosting continually reduces training residuals, eventually fitting pure noise unless controlled by `learning_rate` and `n_iter_no_change` early stopping.
10. **Q: How does `StackingClassifier` prevent the meta-learner from overfitting to base training predictions?**  
    *A*: It generates base predictions using out-of-fold cross-validation (`cv=5`), so the meta-learner only trains on predictions made on unseen validation folds before refitting base models on the full training set.
