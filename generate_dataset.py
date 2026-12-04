"""Generate a reproducible synthetic dataset of 1,000 URLs for Case Study 168."""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42


def generate_dataset(n_samples: int = 1000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_per_class = n_samples // 2

    legit_domains = [
        "chase.com",
        "bankofamerica.com",
        "wellsfargo.com",
        "citibank.com",
        "hdfcbank.com",
        "icicibank.com",
        "sbi.co.in",
        "axisbank.com",
        "paypal.com",
        "stripe.com",
        "visa.com",
        "mastercard.com",
        "capitalone.com",
        "hsbc.com",
        "barclays.co.uk",
        "americanexpress.com",
        "fidelity.com",
        "vanguard.com",
        "schwab.com",
        "coinbase.com",
    ]

    legit_paths = [
        "/",
        "/login",
        "/personal/checking",
        "/business/banking",
        "/credit-cards",
        "/loans/home-mortgage",
        "/help/customer-service",
        "/about-us/security",
        "/savings/rates",
        "/accounts/overview",
        "/support/faq",
        "/investments/retirement",
        "/mobile-app",
        "/contact",
        "/privacy-policy",
    ]

    phish_brands = [
        "chase",
        "paypal",
        "hdfc",
        "sbi",
        "icici",
        "citi",
        "wellsfargo",
        "bankofamerica",
        "hsbc",
        "axis",
        "amex",
        "visa",
    ]
    phish_actions = [
        "verify",
        "secure-login",
        "account-update",
        "kyc-confirm",
        "unlock-card",
        "billing-alert",
        "auth-session",
        "suspend-notice",
        "refund-claim",
        "signin-check",
    ]
    phish_tlds = [".xyz", ".top", ".info", ".tk", ".club", ".online", ".site", ".net", ".biz"]
    phish_paths = [
        "login.php",
        "verify-account",
        "webscr/cmd=_login",
        "auth/confirm-identity",
        "kyc/update-details",
        "secure/session-check",
        "banking/validate",
        "card/reactivate",
    ]

    records = []

    # 1. Legitimate URLs (label = 0)
    for _ in range(n_per_class):
        scheme = "https://" if rng.random() > 0.05 else "http://"
        sub = "www." if rng.random() > 0.35 else rng.choice(["online.", "portal.", "my.", ""])
        domain = rng.choice(legit_domains)
        path = rng.choice(legit_paths)

        # Occasional realistic query or numeric tracking IDs on legitimate URLs (creates realistic overlap!)
        extra = ""
        r = rng.random()
        if r < 0.16:
            extra = f"?page={rng.integers(1, 25)}"
        elif r < 0.28:
            extra = f"/article-{rng.integers(2020, 2027)}"
        elif r < 0.42:
            # Long legitimate marketing/banking deep-links with tracking params & numbers
            extra = (
                f"/offers/card-benefits-{rng.integers(100, 999)}"
                f"?utm_campaign=spring_{rng.integers(2024, 2027)}&ref_id={rng.integers(10000, 999999)}&lang=en_US"
            )

        url = f"{scheme}{sub}{domain}{path}{extra}"

        # Most legitimate banking domains are well-established, ~15% newer subdomains/partner portals
        if rng.random() < 0.15:
            domain_age_days = int(rng.integers(25, 260))
        else:
            domain_age_days = int(rng.integers(380, 9500))

        records.append({"url": url, "domain_age_days": domain_age_days, "is_phishing": 0})

    # 2. Phishing URLs (label = 1)
    for _ in range(n_samples - n_per_class):
        scheme = "http://" if rng.random() < 0.65 else "https://"
        brand = rng.choice(phish_brands)
        action = rng.choice(phish_actions)
        tld = rng.choice(phish_tlds)
        path = rng.choice(phish_paths)

        pattern_roll = rng.random()
        if pattern_roll < 0.18:
            # IP-based phishing URL
            ip = ".".join(str(int(x)) for x in rng.integers(11, 245, size=4))
            url = (
                f"{scheme}{ip}/{brand}/{path}"
                f"?id={rng.integers(10000, 999999)}&token={rng.integers(1000, 9999)}x"
            )
        elif pattern_roll < 0.55:
            # Brand impersonation with hyphens + long query parameters
            num1 = rng.integers(10, 9999)
            num2 = rng.integers(100000, 999999)
            url = (
                f"{scheme}{brand}-{action}-{num1}{tld}/{path}"
                f"?session={num2}&redirect=true&user=@verify_{rng.integers(10, 99)}"
            )
        elif pattern_roll < 0.82:
            # Deceptive multi-subdomain spoofing
            url = (
                f"{scheme}{brand}.com.{action}-{rng.integers(100, 999)}{tld}"
                f"/portal/{path}?ref={rng.integers(10000, 99999)}&auth=1"
            )
        else:
            # Short / stealthy phishing URL (harder edge case: compact length, fewer digits)
            url = f"{scheme}{brand}-auth{tld}/go?u={rng.integers(10, 999)}"

        # Phishing domains are typically newly registered, ~14% compromised older domains
        if rng.random() < 0.14:
            domain_age_days = int(rng.integers(240, 2400))
        else:
            domain_age_days = int(rng.integers(1, 220))

        records.append({"url": url, "domain_age_days": domain_age_days, "is_phishing": 1})

    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Compute exact URL features alongside the raw link list
    df["url_length"] = df["url"].str.len()
    df["digit_count"] = df["url"].str.count(r"\d")
    df["special_char_count"] = df["url"].str.count(r"[^a-zA-Z0-9]")

    # Reorder columns cleanly
    df = df[
        [
            "url",
            "url_length",
            "digit_count",
            "special_char_count",
            "domain_age_days",
            "is_phishing",
        ]
    ]
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phishing_urls.csv"
    dataset = generate_dataset()
    dataset.to_csv(out_path, index=False)
    print(f"Saved {len(dataset)} rows to {out_path} (seed={RANDOM_SEED})")
    print(dataset.head(5).to_string(index=False))
    print("\nClass balance:\n", dataset["is_phishing"].value_counts())
