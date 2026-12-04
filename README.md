# ML-CaseStudy

**Case Study No. 168 — Voting Ensemble for Phishing URL Detection** (with full project documentation, external examiner Viva defense guide, and complete Modules I–IX + Beyond Syllabus ML study guides).

## Quick Start

```bash
# 1. Create/activate virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Regenerate seeded synthetic dataset (1,000 URLs, seed=42)
python generate_dataset.py

# 3. Launch the Streamlit Phishing URL Detector
streamlit run app.py
```

## Model Performance Summary (80/20 Stratified Split, `random_state=42`)

| Model | 5-Fold CV F1 (Train) | Test Accuracy | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble** | `0.9863` | `0.9900` | `0.9804` | `1.0000` | **`0.9901`** |
| **KNN (`k=7`)** | `0.9926` | `0.9900` | `0.9804` | `1.0000` | `0.9901` |
| **Decision Tree (`max_depth=4`)** | `0.9692` | `0.9850` | `0.9709` | `1.0000` | `0.9852` |
| **Logistic Regression** | `0.9671` | `0.9400` | `0.9000` | `0.9900` | `0.9429` |

## Repository Structure

- `generate_dataset.py` — Seeded synthetic phishing/legitimate URL dataset generator (`data/phishing_urls.csv`)
- `phishing_url_detection.ipynb` — Executed Jupyter notebook with Pandas feature extraction, EDA, single vs. soft voting comparison, and model export (`models/phishing_voting_ensemble.joblib`)
- `app.py` — Streamlit link checker web app (`st.text_input`, `st.error`/`st.success`, `st.table`, per-estimator probability breakdown, live blocklist security notice)
- `docs/` — Line-by-line 0-to-100 walkthroughs (`01`–`03`), 8-URL Test Table, and 32-question External Examiner Viva Defense Guide (`04`)
- `syllabus/` — Complete ML exam study guides (2 deep-dive guides per module for Modules I–IX + Beyond Syllabus & 50-Q Rapid-Fire Viva Bank)
