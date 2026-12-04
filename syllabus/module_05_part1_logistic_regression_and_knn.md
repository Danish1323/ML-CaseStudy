# Module V (Part 1): Logistic Regression & K-Nearest Neighbors (KNN)

> **Syllabus Alignment**: *Module V — Supervised Learning: Classification (Logistic Regression, K-Nearest Neighbors).*  
> **Textbook Anchor**: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch* (O'Reilly, 2025), **Chapter 4: Training Models** (Logistic Regression & Softmax Regression, pp. 167–176), **Chapter 1** (Instance-Based Learning & KNN, pp. 21–25), & **Chapter 7** (Curse of Dimensionality, pp. 222–223).  
> **Case Study 168 Connection**: Both `LogisticRegression` and `KNeighborsClassifier(n_neighbors=7)` are core members (paired with `StandardScaler` inside Scikit-Learn Pipelines) of our 3-model Soft Voting Ensemble in [phishing_url_detection.ipynb](file:///Users/danishshaikh1423/ML%20Case%20Study/phishing_url_detection.ipynb).

---

## 0. The Big Picture: From Continuous Numbers to Discrete Decisions

In **Module IV (Regression)**, our goal was predicting an unbounded continuous quantity $\hat{y} \in \mathbb{R}$ (house price, latency, temperature). In **Module V (Classification)**, our target $y$ is a **discrete category**—for Case Study 168, $y \in \{0, 1\}$ where `0` = Legitimate URL and `1` = Phishing URL.

Notice how **Logistic Regression** and **K-Nearest Neighbors (KNN)** sit at *opposite philosophical poles* of supervised learning (Géron, Ch. 1, pp. 21–26):

| Dimension | Logistic Regression | K-Nearest Neighbors (KNN) |
| :--- | :--- | :--- |
| **Learning Paradigm** | **Model-Based** & **Parametric** (learns fixed vector $\boldsymbol{\theta} \in \mathbb{R}^{n+1}$) | **Instance-Based (Lazy)** & **Non-Parametric** (stores training instances) |
| **Decision Boundary** | **Single global linear hyperplane** ($\boldsymbol{\theta}^T \mathbf{x} = 0$) | **Arbitrarily curved local Voronoi boundary** (adapts to pockets) |
| **Training Cost (`fit`)** | Iterative optimization (L-BFGS / SAGA / GD) | **$O(1)$ lazy storage** (or $O(N \log N)$ KD-Tree / Ball-Tree indexing) |
| **Prediction Cost (`predict`)** | Ultra-fast **$O(n)$** dot product | Expensive **$O(N \cdot n)$** distance scan across training rows |
| **Feature Scaling Needed?** | **Yes** (critical for L2 penalty fairness & GD convergence) | **Mandatory** (unscaled large features completely hijack distance!) |
| **Case Study 168 Test F1** | `0.9429` (`89 TN, 11 FP, 1 FN, 99 TP`) | `0.9901` (`98 TN, 2 FP, 0 FN, 100 TP`) |

Understanding *why* KNN beats Logistic Regression (`0.9901` vs `0.9429` Test F1) on Case Study 168—yet why banks still love Logistic Regression as an anchor inside an ensemble—requires mastering both algorithms from Level 0 to Level 100.

---

## 1. Logistic Regression: Level 0 Intuition to Level 100 Math

### 1.1 The Famous Naming Trap & Vivid Analogy

> **Examiner Trap**: *"Why does Logistic Regression have 'Regression' in its name if it performs classification?"*  
> **Answer**: Because internally it computes a **continuous regression score** (specifically, the **log-odds** $t = \boldsymbol{\theta}^T \mathbf{x} \in (-\infty, +\infty)$), and then passes that real number through a squashing function $\sigma(t)$ to output a **continuous probability** $\hat{p} \in (0, 1)$, which is finally thresholded (default $\hat{p} \ge 0.5$) into a class label!

#### Analogy: The Bank Security Risk Dial
Imagine a bank security analyst reading signals from an incoming URL:
- `+1.2` points per extra digit, `+0.5` points per special symbol, `-1.5` points per thousand days of domain age.
- Total risk score $t$ could be `-8.4` (super safe) or `+14.7` (screaming phishing alarm!).
- Raw scores like `-8.4` or `+14.7` aren't probabilities—you can't tell an executive *"there is a `+14.7` chance of phishing."*
- So you wire that dial into a **smooth S-curve gauge (Sigmoid)** calibrated from `0%` to `100%`: extreme negative scores gently flatten toward `0%`, extreme positive scores saturate toward `100%`, and a neutral score of `0` sits right at `50%`!

---

### 1.2 Why Can't We Just Use Linear Regression + Threshold `0.5`?

Suppose someone naively fits ordinary Linear Regression $\hat{y} = \theta_0 + \theta_1 x$ to labels $y \in \{0, 1\}$ and predicts `1` whenever $\hat{y} \ge 0.5$. Two catastrophic failures occur:
1. **Invalid Probabilities**: Linear Regression outputs numbers outside $[0, 1]$ (e.g., $\hat{y} = -2.4$ or $\hat{y} = 3.8$), violating probability axioms.
2. **Outlier Boundary Shift**: Suppose 20 phishing URLs have `digit_count = 10..20` (`y = 1`), and one extreme raw-IP phishing URL has `digit_count = 90` (`y = 1`). Ordinary Least Squares tries to push the straight line up so it passes near `(90, 1.0)`, which **tilts the entire line downward** in the middle and moves the `0.5` cutoff dramatically—misclassifying clear phishing URLs at `digit_count = 11`!

---

### 1.3 The Sigmoid (Logistic) Function $\sigma(t)$

Just like Linear Regression, Logistic Regression first computes a weighted linear combination of features (with bias term $\theta_0$ and $x_0 = 1$):
$$t = \boldsymbol{\theta}^T \mathbf{x} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$$

Then it applies the **Logistic (Sigmoid) function** $\sigma(\cdot)$ (Géron, Ch. 4, Eq. 4-13, p. 168):
$$\hat{p} = h_{\boldsymbol{\theta}}(\mathbf{x}) = \sigma(\boldsymbol{\theta}^T \mathbf{x}) = \frac{1}{1 + e^{-\boldsymbol{\theta}^T \mathbf{x}}}$$

#### Key Mathematical Properties of $\sigma(t)$ (Memorize These!):
1. **Range**: Strictly bounded in $(0, 1)$ for all $t \in (-\infty, +\infty)$.
2. **Center Symmetry**: $\sigma(0) = \frac{1}{1 + e^0} = \mathbf{0.5}$, and $\sigma(-t) = 1 - \sigma(t)$.
3. **Hard Prediction Rule**:
   $$\hat{y} = \begin{cases} 0 & \text{if } \hat{p} < 0.5 \quad (\iff \boldsymbol{\theta}^T \mathbf{x} < 0) \\ 1 & \text{if } \hat{p} \ge 0.5 \quad (\iff \boldsymbol{\theta}^T \mathbf{x} \ge 0) \end{cases}$$
4. **Magic Derivative** (used in Gradient Descent and Backprop in Module IX!):
   $$\sigma'(t) = \sigma(t)\bigl(1 - \sigma(t)\bigr)$$
   Notice at $t = 0$, $\sigma'(0) = 0.5 \times 0.5 = 0.25$ (maximum slope!). As $|t| \to \infty$, $\sigma'(t) \to 0$ (gradient saturation—the famous **vanishing gradient** problem when used inside deep neural networks!).

---

### 1.4 Odds, Log-Odds (Logit), and Interpreting Feature Weights

Why is $\sigma(t)$ shaped like $\frac{1}{1 + e^{-t}}$ instead of some arbitrary S-curve? Let's invert $\hat{p} = \frac{1}{1 + e^{-t}}$ algebraically:
$$\frac{1}{\hat{p}} = 1 + e^{-t} \implies \frac{1 - \hat{p}}{\hat{p}} = e^{-t} \implies \frac{\hat{p}}{1 - \hat{p}} = e^{t}$$

Take the natural logarithm $\ln$ on both sides:
$$\text{logit}(\hat{p}) = \ln\left(\frac{\hat{p}}{1 - \hat{p}}\right) = \boldsymbol{\theta}^T \mathbf{x}$$

- **Probability** $\hat{p} \in (0, 1)$: e.g., $\hat{p} = 0.80$ (80% phishing).
- **Odds** $\frac{\hat{p}}{1 - \hat{p}} \in (0, \infty)$: $\frac{0.80}{0.20} = 4.0$ (*"4-to-1 odds in favor of phishing"*).
- **Log-Odds (Logit)** $\ln(4.0) \approx +1.3863 \in (-\infty, +\infty)$: Logistic Regression assumes **log-odds are a linear function of the features**!

#### Interpreting Weights in Case Study 168:
When we inspected the actual trained `StandardScaler + LogisticRegression` pipeline in Case Study 168 (`models/phishing_voting_ensemble.joblib`), the fitted parameters on standardized features `[url_length, digit_count, special_char_count, domain_age_days]` are:
- Intercept $\theta_0 = -0.5091$
- Weights: $\theta_{\text{length}} = -3.3623$, $\theta_{\text{digits}} = +6.0078$, $\theta_{\text{special}} = +0.5101$, $\theta_{\text{age}} = -3.3395$.
- Look at $\theta_{\text{digits}} = +6.0078$: holding other features fixed, increasing `digit_count` by 1 standard deviation ($+6.48$ digits) adds $+6.0078$ to log-odds, multiplying phishing odds by $e^{6.0078} \approx 406.6\times$!
- Look at $\theta_{\text{age}} = -3.3395$: increasing `domain_age_days` by 1 standard deviation ($+2946.9$ days) lowers log-odds by $-3.3395$, multiplying phishing odds by $e^{-3.3395} \approx 0.035\times$ (drastically safer!).
- *(Wait—why is $\theta_{\text{length}} = -3.3623$ negative even though phishing URLs have higher average length `76.8` vs `50.8`? Because `url_length`, `digit_count`, and `special_char_count` are **multicollinear**! Once `digit_count` and `special_char_count` are accounted for, very long legitimate marketing deep-links like `offers/card-benefits-...` with lots of letters get pulled back toward legitimate—a classic collinearity insight!)*

---

### 1.5 Training Cost Function: Why Binary Cross-Entropy (Log Loss) Instead of MSE?

If we plugged $\hat{p}^{(i)} = \sigma(\boldsymbol{\theta}^T \mathbf{x}^{(i)})$ into Mean Squared Error $\frac{1}{m}\sum (\hat{p}^{(i)} - y^{(i)})^2$, the nested Sigmoid makes the MSE surface **non-convex**, full of flat plateaus and local minima where Gradient Descent gets stuck!

Instead, we maximize the **Likelihood** of observing the true labels (or equivalently, minimize the negative log-likelihood), yielding **Binary Cross-Entropy (Log Loss)** (Géron, Ch. 4, Eq. 4-16 & 4-17, p. 169):

$$c(\boldsymbol{\theta}) = \begin{cases} -\log(\hat{p}) & \text{if } y = 1 \\ -\log(1 - \hat{p}) & \text{if } y = 0 \end{cases}$$

Combining both cases across all $m$ training instances gives the **Logistic Regression Cost Function**:
$$J(\boldsymbol{\theta}) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log\bigl(\hat{p}^{(i)}\bigr) + \bigl(1 - y^{(i)}\bigr) \log\bigl(1 - \hat{p}^{(i)}\bigr) \right]$$

#### Why Log Loss Is Brilliant:
1. **Strictly Convex**: Like a single smooth cereal bowl, $J(\boldsymbol{\theta})$ is guaranteed to have **no local minima**—Gradient Descent (or L-BFGS) is guaranteed to find the global minimum (with appropriate step size)!
2. **Asymmetric Exponential Confidence Penalty**:
   - If $y=1$ and $\hat{p} = 0.99$: cost $= -\ln(0.99) \approx 0.0101$ (tiny).
   - If $y=1$ and $\hat{p} = 0.01$ (confidently wrong!): cost $= -\ln(0.01) \approx 4.6052$ (456× larger!). As $\hat{p} \to 0$, cost shoots to $+\infty$!
3. **No Closed-Form Solution**: Unlike Linear Regression's Normal Equation $\hat{\boldsymbol{\theta}} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$, setting $\nabla J(\boldsymbol{\theta}) = \mathbf{0}$ yields a transcendental equation with no algebraic closed-form solution.
4. **Amazing Gradient Formula**: Take the partial derivative with respect to $\theta_j$ (via chain rule using $\sigma'(t) = \sigma(1-\sigma)$—the $\sigma(1-\sigma)$ terms cancel cleanly!):
   $$\frac{\partial}{\partial \theta_j} J(\boldsymbol{\theta}) = \frac{1}{m} \sum_{i=1}^{m} \left(\sigma(\boldsymbol{\theta}^T \mathbf{x}^{(i)}) - y^{(i)}\right) x_j^{(i)}$$
   Look familiar?! It is **identical in form** to Linear Regression's MSE gradient (just replacing $\boldsymbol{\theta}^T\mathbf{x}$ with $\sigma(\boldsymbol{\theta}^T\mathbf{x})$)!

---

### 1.6 Hand-Worked Numerical Example A: Sigmoid, Log-Odds, Log Loss & Gradient Descent Step

Let's work through a **complete 2-URL numerical example by hand** using standardized features $\mathbf{z} = [z_{\text{length}}, z_{\text{digits}}, z_{\text{age}}]^T$.

Suppose our current parameters are:
$$\boldsymbol{\theta} = [\theta_0 = -0.5,\; \theta_1 = +0.8,\; \theta_2 = +1.2,\; \theta_3 = -1.5]^T$$

We evaluate **two training URLs** (recall $x_0 = 1$ for the bias term):
- **URL A** ($y^{(A)} = 1$, Phishing): $\mathbf{z}^{(A)} = [1,\; +1.0,\; +1.5,\; -1.0]^T$
- **URL B** ($y^{(B)} = 0$, Legitimate — tricky borderline link): $\mathbf{z}^{(B)} = [1,\; +0.5,\; 0.0,\; +0.2]^T$

#### Step 1: Compute Linear Score $t = \boldsymbol{\theta}^T \mathbf{z}$
- **URL A**:
  $$t^{(A)} = (-0.5)(1) + (0.8)(1.0) + (1.2)(1.5) + (-1.5)(-1.0) = -0.5 + 0.8 + 1.8 + 1.5 = \mathbf{+3.6000}$$
- **URL B**:
  $$t^{(B)} = (-0.5)(1) + (0.8)(0.5) + (1.2)(0.0) + (-1.5)(0.2) = -0.5 + 0.4 + 0.0 - 0.3 = \mathbf{-0.4000}$$

#### Step 2: Compute Sigmoid Probability $\hat{p} = \frac{1}{1 + e^{-t}}$ and Odds
- **URL A**:
  $$\hat{p}^{(A)} = \frac{1}{1 + e^{-3.6}} = \frac{1}{1 + 0.02732} = \mathbf{0.9734} \quad (97.34\% \implies \text{Predicts Phishing } 1)$$
  Odds $= \frac{0.9734}{0.0266} = e^{3.6} \approx \mathbf{36.60\text{ to }1}$.
- **URL B**:
  $$\hat{p}^{(B)} = \frac{1}{1 + e^{0.4}} = \frac{1}{1 + 1.49182} = \mathbf{0.4013} \quad (40.13\% < 50\% \implies \text{Predicts Legitimate } 0)$$
  Odds $= \frac{0.4013}{0.5987} = e^{-0.4} \approx \mathbf{0.6703}$.

#### Step 3: Compute Binary Cross-Entropy (Log Loss)
- **URL A** ($y^{(A)} = 1$, uses $-\ln(\hat{p})$):
  $$c^{(A)} = -\ln(0.9734) = \mathbf{0.0270} \quad \text{(very low penalty because } \hat{p} \text{ is confidently right!)}$$
- **URL B** ($y^{(B)} = 0$, uses $-\ln(1 - \hat{p})$):
  $$c^{(B)} = -\ln(1 - 0.4013) = -\ln(0.5987) = \mathbf{0.5130} \quad \text{(moderate penalty for being uncertain at 40\%)}$$
- **Batch Average Log Loss** ($m = 2$):
  $$J(\boldsymbol{\theta}) = \frac{0.0270 + 0.5130}{2} = \mathbf{0.2700}$$
- *(Contrast with an **overconfident mistake**: suppose URL C has $y^{(C)} = 1$ with $t^{(C)} = -3.4 \implies \hat{p}^{(C)} = 0.0323$. Its loss explodes to $-\ln(0.0323) = \mathbf{3.4328}$—over **127× larger** than URL A's loss!)*

#### Step 4: Compute One Batch Gradient Descent Update ($\eta = 0.5$)
First compute the prediction errors $e^{(i)} = \hat{p}^{(i)} - y^{(i)}$:
- $e^{(A)} = 0.9734 - 1 = -0.0266$
- $e^{(B)} = 0.4013 - 0 = +0.4013$

Now compute each partial derivative $\frac{\partial J}{\partial \theta_j} = \frac{1}{2}\bigl(e^{(A)} z_j^{(A)} + e^{(B)} z_j^{(B)}\bigr)$:
- $\nabla_{\theta_0} = \frac{(-0.0266)(1) + (0.4013)(1)}{2} = \frac{0.3747}{2} = \mathbf{+0.1874}$
- $\nabla_{\theta_1} = \frac{(-0.0266)(1.0) + (0.4013)(0.5)}{2} = \frac{-0.0266 + 0.2007}{2} = \mathbf{+0.0870}$
- $\nabla_{\theta_2} = \frac{(-0.0266)(1.5) + (0.4013)(0.0)}{2} = \frac{-0.0399}{2} = \mathbf{-0.0199}$
- $\nabla_{\theta_3} = \frac{(-0.0266)(-1.0) + (0.4013)(0.2)}{2} = \frac{0.0266 + 0.0803}{2} = \mathbf{+0.0534}$

Update $\boldsymbol{\theta}^{(\text{next})} = \boldsymbol{\theta} - 0.5 \nabla_{\boldsymbol{\theta}} J$:
- $\theta_0^{\text{next}} = -0.5 - 0.5(0.1874) = \mathbf{-0.5937}$ (pushes baseline odds down since URL B had 40% false risk!)
- $\theta_1^{\text{next}} = 0.8 - 0.5(0.0870) = \mathbf{+0.7565}$
- $\theta_2^{\text{next}} = 1.2 - 0.5(-0.0199) = \mathbf{+1.2100}$
- $\theta_3^{\text{next}} = -1.5 - 0.5(0.0534) = \mathbf{-1.5267}$

#### Case Study 168 Live Inference Trace (Test URL #5)
Let's trace **Test URL #5** (`http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth`) through our actual saved `LogisticRegression` pipeline:
- Raw features: `[url_length=71, digit_count=9, special_char_count=15, domain_age_days=12]`
- Saved `StandardScaler` means $\mu = [63.61, 6.80, 12.02, 2326.54]$, stds $\sigma = [27.08, 6.48, 4.74, 2946.90]$.
- Standardized $\mathbf{z} = \bigl[\frac{71-63.61}{27.08}, \frac{9-6.80}{6.48}, \frac{15-12.02}{4.74}, \frac{12-2326.54}{2946.90}\bigr] = [+0.2731,\; +0.3385,\; +0.6299,\; -0.7854]$.
- Dot product with actual learned weights $[-3.3623, 6.0078, 0.5101, -3.3395]$ and intercept $-0.5091$:
  $$t = -0.5091 + (-3.3623)(0.2731) + (6.0078)(0.3385) + (0.5101)(0.6299) + (-3.3395)(-0.7854) = \mathbf{+3.5508}$$
- Phishing probability: $\hat{p} = \frac{1}{1 + e^{-3.5508}} = \mathbf{0.9721}$ (**97.21% Phishing**!).

---

### 1.7 Regularization Parameter `C` & Solvers in Scikit-Learn

Unlike `Ridge(alpha=...)` and `Lasso(alpha=...)` in Module IV, Scikit-Learn's `LogisticRegression` uses **`C`** instead of `alpha` (to stay consistent with SVM `SVC(C=...)`!), where:
$$C = \frac{1}{\alpha}$$
The regularized objective (default `penalty="l2"`) minimizes:
$$J_{\text{reg}}(\boldsymbol{\theta}) = C \cdot \sum_{i=1}^{m} \text{LogLoss}\bigl(y^{(i)}, \hat{p}^{(i)}\bigr) + \frac{1}{2} \sum_{j=1}^{n} \theta_j^2$$
*(Note: the bias term $\theta_0$ is NEVER regularized!)*

- **Smaller `C`** (e.g., `C=0.01`) $\implies$ Shrinks weights heavily toward 0 $\implies$ **Stronger regularization** (simpler decision boundary, lower variance, higher bias).
- **Larger `C`** (e.g., `C=100.0`) $\implies$ Weights barely penalized $\implies$ **Weaker regularization** (fits training data tightly, risks overfitting).
- **L1 Regularization** (`penalty="l1"`, requires `solver="liblinear"` or `"saga"`): Drives useless feature weights to **exact zero** (automatic feature selection!).
- **Solvers**:
  - `lbfgs` (default): Quasi-Newton method, fast and accurate for small/medium datasets (used in Case Study 168 with `max_iter=1000`).
  - `liblinear`: Coordinate descent, great for small datasets + L1 penalty.
  - `saga`: Stochastic Average Gradient Descent, supports L1/L2/ElasticNet and scales to **millions of rows**.

---

### 1.8 Multiclass Extension: Softmax Regression (Multinomial Logistic Regression)

What if a bank upgrades from 2 classes (`Legit`, `Phishing`) to $K = 3$ classes (`Legit`, `Phishing`, `Malware`)?
Instead of fitting 1 weight vector $\boldsymbol{\theta}$, **Softmax Regression** maintains a separate parameter vector $\boldsymbol{\theta}^{(k)}$ for each class $k \in \{1, \dots, K\}$ (stored as rows of parameter matrix $\boldsymbol{\Theta}$) (Géron, Ch. 4, pp. 173–176):

1. **Compute class score (logit)** for every class $k$:
   $$s_k(\mathbf{x}) = \bigl(\boldsymbol{\theta}^{(k)}\bigr)^T \mathbf{x}$$
2. **Apply Softmax Function** to turn arbitrary scores into valid probabilities summing to `1.0`:
   $$\hat{p}_k = \sigma(\mathbf{s}(\mathbf{x}))_k = \frac{\exp\bigl(s_k(\mathbf{x})\bigr)}{\sum_{j=1}^{K} \exp\bigl(s_j(\mathbf{x})\bigr)}$$
3. **Predict** the class with highest probability: $\hat{y} = \arg\max_k \hat{p}_k$.
4. **Training Cost Function — Categorical Cross-Entropy**:
   $$J(\boldsymbol{\Theta}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} y_k^{(i)} \log\bigl(\hat{p}_k^{(i)}\bigr)$$
   where $y_k^{(i)} = 1$ if instance $i$ belongs to class $k$, else $0$ (one-hot target!). Notice when $K = 2$, Softmax mathematically collapses right back into Sigmoid + Binary Cross-Entropy! In Scikit-Learn, `LogisticRegression()` uses Softmax (multinomial) automatically whenever there are $> 2$ classes!

---

## 2. K-Nearest Neighbors (KNN): Level 0 Intuition to Level 100 Geometry

### 2.1 The "Neighborhood Detective" Analogy

Suppose you want to know whether a newly arrived house on a street is wealthy or modest, without looking at tax records. You simply walk up to the **$k = 7$ physically closest houses** on the map: if 5 have Ferraris and 2 have compact sedans, you guess **Wealthy** (with confidence $5/7 \approx 71.4\%$).

KNN performs **zero generalization** during training! Instead of building an equation or rule tree, it acts like a **photographic memory filing cabinet**:
1. **Training (`fit(X_train, y_train)`)**: Memorizes the training coordinates and labels (optionally indexing them into a spatial tree).
2. **Prediction (`predict(x_new)`)**: Measures the distance from `x_new` to stored training points, finds the $k$ nearest ones, and takes a **majority vote** (classification) or **mean** (regression).

---

### 2.2 Distance Metrics (Minkowski Family)

For two standardized feature vectors $\mathbf{x}, \mathbf{z} \in \mathbb{R}^n$:
1. **Euclidean Distance ($L_2$, `p=2`, default)**: Straight-line "as the crow flies" distance:
   $$d_2(\mathbf{x}, \mathbf{z}) = \sqrt{\sum_{j=1}^{n} (x_j - z_j)^2}$$
2. **Manhattan / Taxicab Distance ($L_1$, `p=1`)**: Walking along city grid blocks:
   $$d_1(\mathbf{x}, \mathbf{z}) = \sum_{j=1}^{n} |x_j - z_j|$$
   *(Often more robust to single-feature outliers and performs better than Euclidean in higher dimensions!)*
3. **Minkowski Distance ($L_p$)**: Generalizes both (`metric="minkowski"`, `p=...`):
   $$d_p(\mathbf{x}, \mathbf{z}) = \left(\sum_{j=1}^{n} |x_j - z_j|^p\right)^{1/p}$$
4. **Cosine Distance**: Measures the angle between vectors (`1 - cos(theta)`)—standard when working with high-dimensional TF-IDF text vectors where document length shouldn't dominate.

---

### 2.3 Choosing $k$ & Voronoi Tessellation (Bias–Variance Trade-off)

If you partition 2D space so every region belongs to its closest training point, you create a **Voronoi Diagram** (polygonal cells around every point).
- **$k = 1$ (Extreme Overfitting / High Variance)**: Every noisy mislabeled phishing point carves out a tiny isolated island around itself! Training accuracy is **100%** (every point is distance `0` from itself!), but test performance collapses whenever noise exists.
- **$k$ too large (e.g., $k = N$, Extreme Underfitting / High Bias)**: The boundary flattens completely—every query point simply votes with the global majority class of the training set (`50/50` or global prior)!
- **Optimal $k$ (e.g., $k = 7$ in Case Study 168)**: Smooths out single-point anomalies while still wrapping accurately around curved, non-linear pockets (like short stealth phishing links vs long legitimate marketing links!).
- **Why Odd $k$ for Binary Classification?** An odd value (`3, 5, 7`) prevents 50–50 voting ties when `weights="uniform"`.

#### Uniform vs. Distance-Weighted Voting (`weights`)
- **`weights="uniform"`** (default in sklearn & Case Study 168): Every one of the $k$ neighbors gets exactly `1` vote ($\hat{p}_c = \frac{1}{k}\sum_{i \in \mathcal{N}_k} \mathbb{I}(y_i = c)$).
- **`weights="distance"`**: Each neighbor votes with weight $w_i = \frac{1}{d(\mathbf{x}, \mathbf{x}^{(i)}) + \epsilon}$. A neighbor sitting 0.05 units away easily outvotes two neighbors sitting 2.4 units away—naturally breaking ties even for even $k$!

---

### 2.4 Hand-Worked Numerical Example B: KNN With vs. Without Scaling (Plus `weights="distance"`)

Let's prove *mathematically* why `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))` is **non-negotiable** in Case Study 168!

Consider 6 historical URLs described by just 2 features: **`[digit_count, domain_age_days]`**:

| ID | `digit_count` | `domain_age_days` | Label ($y$) | Profile |
| :-: | :-: | :-: | :-: | :--- |
| $P_1$ | `14` | `250` | `1` (Phishing) | High digits, young domain |
| $P_2$ | `15` | `220` | `1` (Phishing) | High digits, young domain |
| $P_3$ | `12` | `260` | `1` (Phishing) | High digits, young domain |
| $P_4$ | `0` | `405` | `0` (Legitimate) | Clean bank URL (`chase.com/login`) |
| $P_5$ | `1` | `410` | `0` (Legitimate) | Clean bank URL (`sbi.co.in/faq`) |
| $P_6$ | `2` | `395` | `0` (Legitimate) | Clean bank URL (`hdfc.com/2025`) |

Now an incoming URL arrives: **Query $Q = [13,\; 400]$** — a **13-digit** spoofed link hosted on a compromised 400-day-old domain! Let's run **$k = 3$ KNN** twice: **Raw (Unscaled)** vs. **Standardized (`StandardScaler`)**.

#### Case 1: WITHOUT Feature Scaling (Raw Euclidean Distance)
Compute $d_{\text{raw}}(Q, P_i) = \sqrt{(d_{\text{digits}})^2 + (d_{\text{age}})^2}$:
- $d_{\text{raw}}(Q, P_1) = \sqrt{(14-13)^2 + (250-400)^2} = \sqrt{1 + 22500} = \mathbf{150.00}$
- $d_{\text{raw}}(Q, P_2) = \sqrt{(15-13)^2 + (220-400)^2} = \sqrt{4 + 32400} = \mathbf{180.01}$
- $d_{\text{raw}}(Q, P_3) = \sqrt{(12-13)^2 + (260-400)^2} = \sqrt{1 + 19600} = \mathbf{140.00}$
- $d_{\text{raw}}(Q, P_4) = \sqrt{(0-13)^2 + (405-400)^2} = \sqrt{169 + 25} = \mathbf{13.93}$
- $d_{\text{raw}}(Q, P_5) = \sqrt{(1-13)^2 + (410-400)^2} = \sqrt{144 + 100} = \mathbf{15.62}$
- $d_{\text{raw}}(Q, P_6) = \sqrt{(2-13)^2 + (395-400)^2} = \sqrt{121 + 25} = \mathbf{12.08}$

**Unscaled Top-3 Nearest Neighbors**: $\{P_6 (0),\; P_4 (0),\; P_5 (0)\}$!  
- **Unscaled Prediction**: **Legitimate (`0`)** with 100% confidence (`0/3` phishing)!
- **Why did it fail?** Because `domain_age_days` squared differences (`150^2 = 22,500`) completely obliterated the massive `13`-digit alarm (`13^2 = 169`)!

#### Case 2: WITH `StandardScaler` ($z = \frac{x - \mu}{\sigma}$ computed on training points)
First compute training means and population standard deviations (`ddof=0`, matching `StandardScaler`):
- `digit_count`: $\mu_1 = \frac{14+15+12+0+1+2}{6} = \mathbf{7.333}$, $\quad \sigma_1 = \mathbf{6.420}$
- `domain_age_days`: $\mu_2 = \frac{250+220+260+405+410+395}{6} = \mathbf{323.333}$, $\quad \sigma_2 = \mathbf{81.018}$

Standardize Query $Q = [13, 400]$:
$$z_Q = \left[\frac{13 - 7.333}{6.420},\; \frac{400 - 323.333}{81.018}\right] = \mathbf{[+0.883,\; +0.946]}$$

Standardize all 6 training points and compute $d_z(Q, P_i)$:
- $P_1 (1)$: $z = [+1.038, -0.905] \implies d_z = \sqrt{(1.038-0.883)^2 + (-0.905-0.946)^2} = \sqrt{0.024 + 3.426} = \mathbf{1.858}$
- $P_2 (1)$: $z = [+1.194, -1.275] \implies d_z = \sqrt{(0.311)^2 + (-2.221)^2} = \mathbf{2.243}$
- $P_3 (1)$: $z = [+0.727, -0.782] \implies d_z = \sqrt{(-0.156)^2 + (-1.728)^2} = \mathbf{1.735}$
- $P_4 (0)$: $z = [-1.142, +1.008] \implies d_z = \sqrt{(-2.025)^2 + (0.062)^2} = \mathbf{2.026}$
- $P_5 (0)$: $z = [-0.986, +1.070] \implies d_z = \sqrt{(-1.869)^2 + (0.124)^2} = \mathbf{1.873}$
- $P_6 (0)$: $z = [-0.831, +0.885] \implies d_z = \sqrt{(-1.714)^2 + (-0.061)^2} = \mathbf{1.714}$

**Scaled Top-3 Nearest Neighbors** (smallest $d_z$):
1. $P_6$ (`1.714`, label `0`)
2. $P_3$ (`1.735`, label `1`)
3. $P_1$ (`1.858`, label `1`)

- **Uniform (`weights="uniform"`) Probability**: $\hat{p}(y=1) = \frac{0 + 1 + 1}{3} = \mathbf{0.6667}$ (**66.67% $\implies$ Phishing `1`!**)
- **Distance-Weighted (`weights="distance"`) Probability**:
  - Weights $w_i = 1 / d_z$: $w_6 = \frac{1}{1.714} = 0.5834$, $\; w_3 = \frac{1}{1.735} = 0.5764$, $\; w_1 = \frac{1}{1.858} = 0.5382$.
  - Sum of weights $= 0.5834 + 0.5764 + 0.5382 = 1.6980$.
  - $\hat{p}_{\text{dist}}(y=1) = \frac{0.5764 + 0.5382}{1.6980} = \mathbf{0.6564}$ (**65.64% $\implies$ Phishing `1`!**)

Notice how **feature scaling completely flipped the verdict** from a false negative (`0%` phishing) to a true positive (`66.7%` phishing) because both features now speak the same unit (standard deviations)!

---

### 2.5 Exact vs. Approximate KNN Search & The Curse of Dimensionality

How does Scikit-Learn actually find the $k$ nearest neighbors without always checking all $N$ rows?
- **`algorithm="brute"`**: Checks every single training point ($O(N \cdot n)$ per query).
- **`algorithm="kd_tree"`**: Binary space-partitioning tree dividing axes recursively—fast in low dimensions ($n \le 20$), drops to brute-force speed when $n$ grows.
- **`algorithm="ball_tree"`**: Nests data inside hyperspheres—handles slightly higher dimensions and non-Euclidean metrics better than KD-Tree.
- **`algorithm="auto"`** (default): Scikit-Learn picks the best index automatically based on $N, n$, and metric.

#### The Curse of Dimensionality (Géron, Ch. 7, pp. 222–223)
Why does KNN break down when you have 500 or 2,000 features (e.g., raw bag-of-words or high-res pixels without PCA)?
- In a 1D unit line $[0,1]$, covering 10% of the volume takes a segment of length `0.10`.
- In a 100D unit hypercube $[0,1]^{100}$, a cube containing 10% of the volume needs side length $0.10^{1/100} \approx \mathbf{0.977}$—almost the entire box!
- Worse, in high dimensions, random points all sit near the corners/surface and the **ratio between nearest neighbor distance and farthest neighbor distance approaches `1.0`**! Every neighbor looks equally far away, ruining distance-based voting!
- *(Case Study 168 only has **4 dense features**, which is why `KNeighborsClassifier(n_neighbors=7)` thrives with `0.9901` Test F1!)*

---

## 3. Full Runnable Scikit-Learn Implementation (Case Study 168 + Diagnostics)

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, f1_score, log_loss

# 1. Load Case Study 168 dataset (1,000 URLs, balanced 500/500)
df = pd.read_csv("data/phishing_urls.csv")
feature_cols = ["url_length", "digit_count", "special_char_count", "domain_age_days"]
X, y = df[feature_cols], df["is_phishing"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 2. Logistic Regression Pipeline (C=1.0 default L2 regularization)
lr_pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=42),
)
lr_pipe.fit(X_train, y_train)

# Inspect learned weights & log loss
scaler = lr_pipe.named_steps["standardscaler"]
clf = lr_pipe.named_steps["logisticregression"]
for name, w in zip(feature_cols, clf.coef_[0]):
    print(f"Weight({name:18s}) = {w:+.4f} | Odds Multiplier per 1-SD = {np.exp(w):.3f}x")
print(f"Intercept = {clf.intercept_[0]:+.4f}")

lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
lr_preds = lr_pipe.predict(X_test)
print(f"LR Test F1: {f1_score(y_test, lr_preds):.4f} | Test Log Loss: {log_loss(y_test, lr_probs):.4f}")

# 3. Compare Unscaled KNN vs Scaled KNN (proving why StandardScaler is critical!)
# Verified on Case Study 168: Unscaled F1 = 0.8835 vs Scaled F1 = 0.9901 (+10.66%!)
knn_unscaled = KNeighborsClassifier(n_neighbors=7)
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

knn_unscaled.fit(X_train, y_train)
knn_scaled.fit(X_train, y_train)

print(f"Unscaled KNN Test F1: {f1_score(y_test, knn_unscaled.predict(X_test)):.4f}")
print(f"Scaled   KNN Test F1: {f1_score(y_test, knn_scaled.predict(X_test)):.4f}")

# 4. Sweep k from 1 to 21 using 5-fold CV on training data only
for k in [1, 3, 5, 7, 11, 15, 21]:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1").mean()
    print(f"k={k:2d} -> 5-Fold Train CV F1: {cv_f1:.4f}")
```

---

## 4. Common Pitfalls & Exam Traps

1. **Fitting `StandardScaler` on the full dataset BEFORE `train_test_split` (Data Leakage!)**: Never call `scaler.fit_transform(X)` before splitting! Test-set mean and variance leak into training folds. Always wrap `StandardScaler()` inside `make_pipeline(...)`.
2. **Confusing `C` with $\alpha$ in `LogisticRegression`**: Students routinely say *"higher `C` means stronger regularization."* **WRONG!** $C = 1/\alpha$, so **smaller `C`** (e.g., `0.01`) = stronger regularization!
3. **Thinking Logistic Regression needs `max_iter=100` always**: If features aren't scaled or $C$ is very large, `lbfgs` throws `ConvergenceWarning: lbfgs failed to converge`. Solution: **scale features** and raise `max_iter=1000`.
4. **Using KNN with One-Hot Encoded Categorical Features + Large Numerical Features Without Scaling**: Dummy variables are `{0, 1}` while `domain_age_days` goes up to `9,500`, effectively zeroing out categorical distance.
5. **Deploying Vanilla KNN to High-Volume Streaming Gateways**: Even though KNN got `0.9901` Test F1 on 1,000 URLs, storing 50 million historical URLs and running exact KNN at inference time breaks real-time latency SLAs ($O(N \cdot n)$)!
6. **Using $k=1$ Without Checking CV**: $k=1$ gives `1.0000` training accuracy (a classic trap!) while crumbling on noisy unseen data.

---

## 5. Tough External Examiner Viva Q&As (Module V — Part 1)

### Q1. Why do we minimize Binary Cross-Entropy (Log Loss) instead of MSE when training Logistic Regression?
**Answer**: Passing a linear score $\boldsymbol{\theta}^T \mathbf{x}$ through the non-linear Sigmoid function $\sigma(t)$ inside MSE produces a **non-convex** cost surface with flat regions and local minima, so Gradient Descent is not guaranteed to converge to the global minimum. Binary Cross-Entropy $-\frac{1}{m}\sum [y\log\hat{p} + (1-y)\log(1-\hat{p})]$ is **strictly convex**, guarantees a unique global minimum, and produces a clean linear error gradient $(\hat{p} - y)x_j$ without vanishing $\sigma'(t)$ terms.

### Q2. Why is there no "Normal Equation" closed-form solution for Logistic Regression?
**Answer**: Because setting $\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \frac{1}{m} \mathbf{X}^T (\sigma(\mathbf{X}\boldsymbol{\theta}) - \mathbf{y}) = \mathbf{0}$ yields a **non-linear transcendental system** involving $\frac{1}{1+e^{-\boldsymbol{\theta}^T\mathbf{x}}}$ that cannot be inverted algebraically like $(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$. Therefore, numerical iterative optimizers (`lbfgs`, `saga`, Newton-CG, or SGD) must be used.

### Q3. Why did `KNeighborsClassifier(n_neighbors=7)` achieve `0.9901` Test F1 while `LogisticRegression` only got `0.9429` on Case Study 168?
**Answer**: Look at our dataset generation in [generate_dataset.py](file:///Users/danishshaikh1423/ML%20Case%20Study/generate_dataset.py): legitimate links include **long deep marketing links with tracking numbers** (`url_length > 100`, `digit_count ~ 12`, `domain_age_days > 400`), while phishing includes **stealthy short links** (`url_length ~ 35`, `domain_age_days < 220`) AND **compromised older domains** (`domain_age_days > 300`). A single flat hyperplane ($\boldsymbol{\theta}^T \mathbf{x} = 0$) cannot bend around both pockets simultaneously (`11 FP, 1 FN`), whereas KNN's non-parametric local neighborhoods adapt directly to multi-pocket clusters (`2 FP, 0 FN`)!

### Q4. Wait—if KNN (`0.9901`) matched the Ensemble (`0.9901`) on the 200-row test set, why didn't you just deploy KNN alone instead of a Soft Voting Ensemble?
**Answer**: Two reasons: (1) On 1,000 synthetic rows, a 200-sample test set has discrete resolution (`0.005` per row); relying solely on one instance-based learner risks brittle boundary behavior on novel real-world inputs outside training clusters (high local variance). (2) Blending `LogisticRegression` (global linear trend), `DecisionTreeClassifier` (crisp threshold rules), and `KNeighborsClassifier` (local density) via `voting="soft"` produces smoother, better-calibrated probabilities across unseen edge cases while giving human analysts transparent per-model agreement in `app.py`.

### Q5. What happens to Logistic Regression weights if two features are 100% collinear ($x_2 = 2x_1$) with `C = infinity` vs finite `C`?
**Answer**: Without regularization (`C` huge / `penalty=None`), the weights $\theta_1$ and $\theta_2$ become non-unique and can blow up toward $\pm\infty$ in opposite directions (especially if data is linearly separable!). With default L2 regularization (`C=1.0`), the $\frac{1}{2}\|\boldsymbol{\theta}\|_2^2$ penalty distributes weight equally across correlated features (keeping weights bounded and finite).

### Q6. What happens if training data is 100% linearly separable and you disable regularization in Logistic Regression?
**Answer**: Log Loss tries to push $\hat{p} \to 1$ for positives and $\hat{p} \to 0$ for negatives, which requires $t = \boldsymbol{\theta}^T \mathbf{x} \to \pm\infty$! Without L2 regularization (`penalty=None`), the weight vector $\|\boldsymbol{\theta}\|$ grows unboundedly toward infinity and optimization never settles! Adding finite `C` (`l2` penalty) bounds $\|\boldsymbol{\theta}\|$ cleanly.

### Q7. How do you explain KNN's "Decision Boundary" mathematically, and how does `k` control bias vs. variance?
**Answer**: For $k=1$, KNN partitions feature space into a **Voronoi tessellation**—highly jagged, non-linear cells around every training point (`High Variance / Low Bias`, sensitive to single outliers). As $k$ grows toward $N$, the decision boundary smooths out and ignores local clusters (`High Bias / Low Variance`), eventually degenerating to predicting the global majority class everywhere.

### Q8. How does Scikit-Learn's `LogisticRegression` handle a 4-class classification problem?
**Answer**: By default in modern Scikit-Learn, for $K > 2$ classes it trains **Multinomial Logistic Regression (Softmax Regression)** using Cross-Entropy loss across all $K$ classes simultaneously, outputting a normalized probability vector summing to `1.0`. (Note: historically One-vs-Rest / OvR was also available via `multi_class='ovr'`, though multinomial/Softmax is now standard.)

### Q9. What breaks KNN in 1,000-dimensional data, and how would you fix it before running KNN?
**Answer**: **The Curse of Dimensionality** (Géron Ch. 7): in high dimensions, almost every point is nearly equidistant from every other point, and most points sit near the boundary of the hypercube, destroying the notion of "nearest neighbor." Fixes: (1) Apply **PCA** or feature selection first to compress into dense informative dimensions, (2) Use `metric="cosine"` or Manhattan (`p=1`) when appropriate, or (3) Switch to linear/tree/neural models.

### Q10. Suppose you run `knn.predict_proba(X_test)` with `k=7` and `weights="uniform"`. What are the *only* possible probability values KNN can output?
**Answer**: Since it divides integer vote counts out of `7`, `predict_proba` is strictly quantized to the 8 discrete multiples of $1/7$: $\{0/7, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 7/7\} = \{0.000, 0.143, 0.286, 0.429, 0.571, 0.714, 0.857, 1.000\}$! Switching to `weights="distance"` produces continuous probabilities weighted by $1/d$.
