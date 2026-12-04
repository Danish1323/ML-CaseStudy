"""Streamlit Link Checker App for Case Study 168: Voting Ensemble for Phishing URL Detection."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Phishing URL Detector — Case Study 168",
    page_icon="🛡️",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_voting_ensemble.joblib"
FEATURE_COLS = ["url_length", "digit_count", "special_char_count", "domain_age_days"]


@st.cache_resource
def load_ensemble_model():
    return joblib.load(MODEL_PATH)


def extract_url_features(url: str, domain_age_days: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "url_length": len(url),
                "digit_count": sum(ch.isdigit() for ch in url),
                "special_char_count": sum(not ch.isalnum() for ch in url),
                "domain_age_days": int(domain_age_days),
            }
        ],
        columns=FEATURE_COLS,
    )


st.title("🛡️ Bank Email Phishing URL Detector")
st.caption(
    "Case Study 168 — Soft Voting Ensemble (`LogisticRegression` + `DecisionTreeClassifier` + `KNeighborsClassifier`)"
)

if not MODEL_PATH.exists():
    st.error(f"Trained model not found at `{MODEL_PATH}`. Run `phishing_url_detection.ipynb` first.")
    st.stop()

model = load_ensemble_model()

# Optional preset selector in sidebar for quick examiner demo of the 8 test URLs
SAMPLE_URLS = {
    "Custom URL (type below)": ("https://www.chase.com/personal/checking", 4500),
    "Test 1 — Chase Legit": ("https://www.chase.com/personal/checking", 4500),
    "Test 2 — PayPal Legit": ("https://www.paypal.com/us/home", 8200),
    "Test 3 — HDFC Legit": ("https://online.hdfcbank.com/login", 5100),
    "Test 4 — SBI Legit": ("https://www.sbi.co.in/web/personal-banking", 6200),
    "Test 5 — Spoofed Chase Domain": (
        "http://chase-verify-account-882.xyz/login.php?session=991823&user=@auth",
        12,
    ),
    "Test 6 — Raw IP PayPal Phish": (
        "http://192.168.44.19/paypal/webscr/cmd=_login?id=482910&token=991x",
        3,
    ),
    "Test 7 — Multi-Subdomain SBI Phish": (
        "https://sbi.com.kyc-confirm-419.top/portal/kyc/update-details?ref=77211&auth=1",
        18,
    ),
    "Test 8 — HDFC Card Unlock Phish": (
        "http://hdfc-unlock-card-305.info/auth/confirm-identity?session=551029&redirect=true",
        27,
    ),
}

with st.sidebar:
    st.header("Quick Demo Presets")
    selected_preset = st.selectbox("Load a sample test case:", list(SAMPLE_URLS.keys()))
    preset_url, preset_age = SAMPLE_URLS[selected_preset]
    st.markdown("---")
    st.markdown(
        "**Production Security Note**\n\n"
        "URL lexical features and domain age are heuristics. "
        "In production, **combine this model with live blocklists** "
        "(e.g., Google Safe Browsing, PhishTank, and internal SOC feeds) "
        "to catch compromised legitimate domains and zero-day shorteners."
    )

col1, col2 = st.columns([3, 1])
with col1:
    url_input = st.text_input(
        "Paste suspicious URL here:",
        value=preset_url,
        placeholder="https://example.com/login",
    )
with col2:
    domain_age_input = st.number_input(
        "Domain age (days)",
        min_value=0,
        max_value=15000,
        value=preset_age,
        step=1,
        help="Simulated WHOIS domain age in days (newer domains are higher risk).",
    )

if url_input.strip():
    clean_url = url_input.strip()
    features_df = extract_url_features(clean_url, domain_age_input)

    pred = int(model.predict(features_df)[0])
    probs = model.predict_proba(features_df)[0]
    phish_prob = float(probs[1])
    legit_prob = float(probs[0])

    st.subheader("Verdict")
    if pred == 1:
        st.error(
            f"🚨 **PHISHING DETECTED** — Flagged as suspicious "
            f"(Ensemble phishing probability: **{phish_prob:.1%}**)"
        )
    else:
        st.success(
            f"✅ **LEGITIMATE URL** — Appears safe based on URL structure & domain age "
            f"(Ensemble legitimate probability: **{legit_prob:.1%}**)"
        )

    st.subheader("Extracted URL Features")
    st.table(features_df)

    st.subheader("Soft Voting Breakdown (Individual Estimators)")
    estimator_labels = {
        "lr": "Logistic Regression",
        "dt": "Decision Tree",
        "knn": "K-Nearest Neighbors (k=7)",
    }
    vote_rows = []
    for key, label in estimator_labels.items():
        est = model.named_estimators_[key]
        est_prob = float(est.predict_proba(features_df)[0][1])
        est_pred = "Phishing" if est_prob >= 0.5 else "Legitimate"
        vote_rows.append(
            {
                "Classifier": label,
                "Phishing Probability": f"{est_prob:.2%}",
                "Individual Verdict": est_pred,
            }
        )
    vote_rows.append(
        {
            "Classifier": "Soft Voting Ensemble (Average)",
            "Phishing Probability": f"{phish_prob:.2%}",
            "Individual Verdict": "Phishing" if pred == 1 else "Legitimate",
        }
    )
    st.table(pd.DataFrame(vote_rows))

    st.info(
        "ℹ️ **Note:** URL features should be combined with **live blocklists** "
        "(e.g., Google Safe Browsing / PhishTank) before allowing or blocking customer email links."
    )
else:
    st.warning("Enter or paste a URL above to analyze it.")
