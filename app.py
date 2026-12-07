import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score, roc_curve
import streamlit as st

st.set_page_config(
    page_title="Credit Risk Scorecard | Lending Club PD Model",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUT_DIR = Path("outputs")
DATA_PATH = Path("data/scorecard_clean.parquet")


# -----------------------------------------------------------------------------
# Cached Data Loaders
# -----------------------------------------------------------------------------
@st.cache_data
def load_metadata():
    with open(OUT_DIR / "scorecard_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(OUT_DIR / "validation_summary.json", "r", encoding="utf-8") as f:
        val_sum = json.load(f)
    with open(OUT_DIR / "manual_binning_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)
    return meta, val_sum, specs


@st.cache_data
def load_summary_tables():
    iv_df = pd.read_csv(OUT_DIR / "manual_iv_summary.csv")
    woe_df = pd.read_csv(OUT_DIR / "manual_woe_tables.csv")
    pts_df = pd.read_csv(OUT_DIR / "scorecard_points_table.csv")
    coef_df = pd.read_csv(OUT_DIR / "model_coefficients_vif.csv")
    opt_df = pd.read_csv(OUT_DIR / "manual_vs_optbinning.csv")
    disc_df = pd.read_csv(OUT_DIR / "validation_discrimination.csv")
    cal_df = pd.read_csv(OUT_DIR / "validation_calibration_deciles.csv")
    psi_df = pd.read_csv(OUT_DIR / "validation_psi_score.csv")
    csi_df = pd.read_csv(OUT_DIR / "validation_csi_features.csv")
    cutoff_df = pd.read_csv(OUT_DIR / "cutoff_table_oot.csv")
    return iv_df, woe_df, pts_df, coef_df, opt_df, disc_df, cal_df, psi_df, csi_df, cutoff_df


@st.cache_data
def load_vintage_summary():
    vint_csv = OUT_DIR / "vintage_summary.csv"
    if vint_csv.exists():
        return pd.read_csv(vint_csv).sort_values("issue_year")
    df = pd.read_parquet(DATA_PATH, columns=["issue_year", "sample_split", "default_flag"])
    vint = (
        df.groupby(["issue_year", "sample_split"], as_index=False)
        .agg(n_loans=("default_flag", "count"), n_bad=("default_flag", "sum"), bad_rate=("default_flag", "mean"))
        .sort_values("issue_year")
    )
    return vint


@st.cache_data
def load_scored_data():
    dev_s = pd.read_parquet(OUT_DIR / "scored_dev.parquet")
    oot_s = pd.read_parquet(OUT_DIR / "scored_oot.parquet")
    return dev_s, oot_s


@st.cache_data
def compute_roc_ks_curves():
    dev_s, oot_s = load_scored_data()
    roc_data = {}
    for label, sub in [("DEV (2007-2013)", dev_s), ("OOT (2014-2015)", oot_s)]:
        fpr, tpr, _ = roc_curve(sub["default_flag"], sub["pd_pred"])
        auc = roc_auc_score(sub["default_flag"], sub["pd_pred"])
        step = max(1, len(fpr) // 350)
        roc_data[label] = {
            "fpr": fpr[::step],
            "tpr": tpr[::step],
            "auc": auc,
            "gini": 2 * auc - 1,
        }

    # KS curve on OOT
    oot_sorted = oot_s.sort_values("score_exact").reset_index(drop=True)
    oot_sorted["pop_pct"] = (np.arange(len(oot_sorted)) + 1) / len(oot_sorted) * 100
    oot_sorted["cum_bad"] = oot_sorted["default_flag"].cumsum() / oot_sorted["default_flag"].sum() * 100
    oot_sorted["cum_good"] = (1 - oot_sorted["default_flag"]).cumsum() / (1 - oot_sorted["default_flag"]).sum() * 100
    diff = np.abs(oot_sorted["cum_bad"] - oot_sorted["cum_good"])
    ks_idx = int(diff.idxmax())
    ks_info = {
        "ks_val": float(diff.iloc[ks_idx]),
        "ks_pop_pct": float(oot_sorted.loc[ks_idx, "pop_pct"]),
        "ks_cum_bad": float(oot_sorted.loc[ks_idx, "cum_bad"]),
        "ks_cum_good": float(oot_sorted.loc[ks_idx, "cum_good"]),
        "ks_score": float(oot_sorted.loc[ks_idx, "score_points"]),
    }
    step = max(1, len(oot_sorted) // 400)
    ks_curve = oot_sorted.iloc[::step][["pop_pct", "cum_bad", "cum_good", "score_points"]].copy()
    return roc_data, ks_curve, ks_info


# -----------------------------------------------------------------------------
# Live Applicant Binning & Scoring Helper
# -----------------------------------------------------------------------------
def map_numeric_bin(val: Any, edges: list[float]) -> str:
    if val is None or pd.isna(val):
        return "Missing"
    cat = pd.cut(np.array([float(val)]), bins=np.asarray(edges, dtype=float), include_lowest=True)[0]
    return str(cat)


def score_single_applicant(inputs: dict, specs: dict, pts_df: pd.DataFrame, coef_df: pd.DataFrame, meta: dict):
    purpose_map = {
        "credit_card": "Low_Risk (CreditCard/Car/Wedding)",
        "car": "Low_Risk (CreditCard/Car/Wedding)",
        "wedding": "Low_Risk (CreditCard/Car/Wedding)",
        "home_improvement": "LowMed_Risk (HomeImp/MajorPurch)",
        "major_purchase": "LowMed_Risk (HomeImp/MajorPurch)",
        "debt_consolidation": "Medium_Risk (DebtConsolidation)",
        "other": "High_Risk (Other/Med/House/Vac)",
        "medical": "High_Risk (Other/Med/House/Vac)",
        "vacation": "High_Risk (Other/Med/House/Vac)",
        "house": "High_Risk (Other/Med/House/Vac)",
        "educational": "High_Risk (Other/Med/House/Vac)",
        "moving": "VeryHigh_Risk (SmallBiz/Moving/Renew)",
        "renewable_energy": "VeryHigh_Risk (SmallBiz/Moving/Renew)",
        "small_business": "VeryHigh_Risk (SmallBiz/Moving/Renew)",
    }

    home_val = inputs["home_ownership"]
    if home_val in ("RENT", "OTHER"):
        home_bin = "RENT_OTHER"
    else:
        home_bin = home_val

    inq = inputs["inq_last_6mths"]
    inq_bin = "3+" if inq >= 3 else str(int(inq))

    lti = inputs["loan_amnt"] / max(inputs["annual_inc"], 1.0)
    open_ratio = inputs["open_acc"] / max(inputs["total_acc"], 1.0)

    raw_vals: dict[str, Any] = {
        "int_rate": inputs["int_rate"],
        "fico_mid": inputs["fico_mid"],
        "annual_inc": inputs["annual_inc"],
        "loan_to_income": lti,
        "dti": inputs["dti"],
        "revol_util": inputs["revol_util"],
        "inq_last_6mths": inq_bin,
        "home_ownership_clean": home_bin,
        "purpose": purpose_map.get(inputs["purpose"], "High_Risk (Other/Med/House/Vac)"),
        "open_to_total_acc": open_ratio,
    }

    beta_map = dict(zip(coef_df["variable"], coef_df["coef"]))
    log_odds_bad = float(beta_map["const"])
    total_points = int(meta["base_points_int"])
    breakdown = []

    for var in meta["final_features"]:
        cfg = specs[var]
        if cfg["kind"] == "numeric_edges":
            b_label = map_numeric_bin(raw_vals[var], cfg["edges"])
        else:
            b_label = str(raw_vals[var])

        woe_val = float(cfg["woe_map"].get(b_label, 0.0))
        row_match = pts_df[(pts_df["variable"] == var) & (pts_df["bin"] == b_label)]
        pts = int(row_match["points"].iloc[0]) if len(row_match) > 0 else 0
        beta_j = float(beta_map[var])
        log_odds_bad += beta_j * woe_val
        total_points += pts

        val_display = (
            f"{raw_vals[var]:.2f}" if isinstance(raw_vals[var], float) else str(raw_vals[var])
        )
        breakdown.append({
            "Variable": var,
            "Input Value": val_display,
            "Assigned Bin": b_label,
            "WoE": round(woe_val, 3),
            "Points": pts,
        })

    pd_exact = 1.0 / (1.0 + np.exp(-log_odds_bad))
    return total_points, pd_exact, pd.DataFrame(breakdown)


# -----------------------------------------------------------------------------
# Load All Artifacts
# -----------------------------------------------------------------------------
meta, val_sum, specs = load_metadata()
iv_df, woe_df, pts_df, coef_df, opt_df, disc_df, cal_df, psi_df, csi_df, cutoff_df = load_summary_tables()
vint_df = load_vintage_summary()
dev_s, oot_s = load_scored_data()

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
st.sidebar.title("🏦 Scorecard Controls")
st.sidebar.markdown(
    """
    **Model:** 10-Variable Logistic Regression (WoE)  
    **Universe:** Lending Club 36-Month Loans (`2007–2015`)  
    **Dev Sample:** `172,988` (`2007–2013`)  
    **OOT Sample:** `445,596` (`2014–2015`)
    """
)
policy_cutoff = st.sidebar.slider(
    "Policy Approval Score Cut-Off (>=)",
    min_value=490,
    max_value=575,
    value=535,
    step=1,
    help="Applicants with Scorecard Points >= this threshold are Approved.",
)
st.sidebar.info(
    "💡 **Recommended Cut-Off: 535**\n\n"
    "Approves **79.95%** of OOT loans while cutting portfolio bad rate from **14.46%** to **11.59%** (-2.88 pp)."
)

with st.sidebar.expander("📚 Quick Glossary for Beginners"):
    st.markdown(
        """
        - **PD:** Probability of Default.
        - **WoE:** `ln(%Good / %Bad)` — higher WoE = safer bin.
        - **IV:** Information Value — predictive power (`<0.02` drop, `0.1–0.3` useful).
        - **Gini / KS:** Rank-ordering separation metrics.
        - **PSI:** Population Stability Index (`<0.10` stable, `>0.25` shifted).
        """
    )

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title("Lending Club Application Scorecard — Interactive Risk Dashboard")
st.caption(
    "An interpretable Probability of Default (PD) model built with DuckDB SQL, Manual WoE Binning, "
    "Statsmodels Logistic Regression, Points Scaling (600 @ 50:1, PDO=20), and Out-of-Time Validation."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Data & Portfolio Overview",
    "2️⃣ WoE Binning & Scorecard",
    "3️⃣ Live Applicant Scorer",
    "4️⃣ OOT Validation & PSI",
    "5️⃣ Cut-Off Policy Simulator",
])

# =============================================================================
# TAB 1: Portfolio Overview & Feature IV
# =============================================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Matured 36m Loans", f"{meta['dev_rows'] + meta['oot_rows']:,}", "2007–2015")
    c2.metric("DEV Sample (2007–13)", f"{meta['dev_rows']:,}", "12.43% Default Rate")
    c3.metric("OOT Sample (2014–15)", f"{meta['oot_rows']:,}", "14.46% Default Rate")
    c4.metric("OOT Gini / KS", "0.3448 / 25.10%", "+0.0159 vs DEV")
    c5.metric("Score PSI (DEV vs OOT)", f"{val_sum['psi_dev_vs_oot']:.4f}", "Green (< 0.10)")

    st.markdown("---")
    col_l, col_r = st.columns([1.15, 1])

    with col_l:
        st.subheader("Vintage Volume & Default Rate (2007–2015)")
        fig_vint = make_subplots(specs=[[{"secondary_y": True}]])
        colors_v = ["#2b5c8f" if s == "DEV" else "#d95f02" for s in vint_df["sample_split"]]
        fig_vint.add_trace(
            go.Bar(
                x=vint_df["issue_year"].astype(str),
                y=vint_df["n_loans"],
                name="Loan Count",
                marker_color=colors_v,
                opacity=0.45,
            ),
            secondary_y=False,
        )
        fig_vint.add_trace(
            go.Scatter(
                x=vint_df["issue_year"].astype(str),
                y=vint_df["bad_rate"] * 100,
                name="Default Rate (%)",
                mode="lines+markers",
                line=dict(color="#b2182b", width=3),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )
        fig_vint.add_vline(x=6.5, line_dash="dash", line_color="#334155")
        fig_vint.update_yaxes(title_text="Originated 36m Loans", secondary_y=False)
        fig_vint.update_yaxes(title_text="Default Rate (%)", secondary_y=True)
        fig_vint.update_layout(height=410, margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_vint, width="stretch")

    with col_r:
        st.subheader("Feature Selection by Information Value (DEV)")
        iv_plot = iv_df.sort_values("iv_dev", ascending=True).copy()
        iv_plot["Status"] = np.where(
            iv_plot["variable"] == "closed_acc",
            "Dropped (VIF/Sign Flip)",
            np.where(iv_plot["iv_dev"] >= 0.02, "Selected (Final 10)", "Dropped (IV < 0.02)"),
        )
        fig_iv = px.bar(
            iv_plot,
            x="iv_dev",
            y="variable",
            color="Status",
            orientation="h",
            color_discrete_map={
                "Selected (Final 10)": "#2b5c8f",
                "Dropped (IV < 0.02)": "#cbd5e1",
                "Dropped (VIF/Sign Flip)": "#f59e0b",
            },
            labels={"iv_dev": "Information Value (DEV)", "variable": ""},
        )
        fig_iv.add_vline(x=0.02, line_dash="dash", line_color="#d95f02")
        fig_iv.add_vline(x=0.10, line_dash="dot", line_color="#1b7837")
        fig_iv.update_layout(height=410, margin=dict(l=10, r=10, t=30, b=20), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_iv, width="stretch")

    with st.expander("🧠 Why these SQL rules matter (Right-Censoring, Leakage & Schema Drift)"):
        st.markdown(
            """
            1. **Right-Censoring Guard:** A 36-month loan issued in 2017–2018 had not finished its 3-year term by end of 2018, so `loan_status = Current` hides future defaults. Filtering to `2007–2015` 36-month resolved loans guarantees full maturity.
            2. **Killing Data Leakage:** All post-origination columns (`total_pymnt`, `recoveries`, `out_prncp`, `last_pymnt_d`, `last_fico_range_*`, `hardship_*`) were excluded in SQL so only application-time features remain.
            3. **Avoiding Schema-Change PSI Drift:** Extended bureau variables like `mort_acc` and `bc_util` were 0% populated before mid-2012 (30% missing in DEV vs 0% missing in OOT). Keeping features consistently populated across 2007–2015 prevents artificial missingness drift.
            """
        )

# =============================================================================
# TAB 2: WoE Binning & Scorecard Explorer
# =============================================================================
with tab2:
    st.subheader("Explore Monotonic WoE Bins & Scorecard Points")
    sel_var = st.selectbox("Choose a Scorecard Variable:", meta["final_features"], index=0)

    sub_pts = pts_df[pts_df["variable"] == sel_var].copy()
    fig_woe = make_subplots(specs=[[{"secondary_y": True}]])
    bar_cols = ["#2b5c8f" if w >= 0 else "#c51b7d" for w in sub_pts["woe"]]
    fig_woe.add_trace(
        go.Bar(x=sub_pts["bin"], y=sub_pts["woe"], name="WoE (Higher = Safer)", marker_color=bar_cols, opacity=0.85),
        secondary_y=False,
    )
    fig_woe.add_trace(
        go.Scatter(
            x=sub_pts["bin"],
            y=sub_pts["bad_rate"] * 100,
            name="DEV Bad Rate (%)",
            mode="lines+markers",
            line=dict(color="#111827", width=2.5),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig_woe.update_yaxes(title_text="Weight of Evidence (WoE)", secondary_y=False)
    fig_woe.update_yaxes(title_text="Default Rate (%)", secondary_y=True)
    fig_woe.update_layout(
        title=f"{sel_var} — Total DEV IV = {sub_pts['iv_bin'].sum():.4f} | Logit Beta = {sub_pts['coef'].iloc[0]:.4f}",
        height=390,
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_woe, width="stretch")

    disp_pts = sub_pts[["bin", "total", "bad", "pct_total", "bad_rate", "woe", "iv_bin", "points"]].rename(
        columns={
            "bin": "Bin",
            "total": "DEV Loans",
            "bad": "Defaults",
            "pct_total": "% Pop",
            "bad_rate": "Bad Rate",
            "woe": "WoE",
            "iv_bin": "Bin IV",
            "points": "Scorecard Points",
        }
    )
    disp_pts["% Pop"] = [f"{v * 100:.2f}%" for v in disp_pts["% Pop"]]
    disp_pts["Bad Rate"] = [f"{v * 100:.2f}%" for v in disp_pts["Bad Rate"]]
    disp_pts["WoE"] = [f"{v:+.4f}" for v in disp_pts["WoE"]]
    disp_pts["Bin IV"] = [f"{v:.4f}" for v in disp_pts["Bin IV"]]
    st.dataframe(disp_pts, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Final Logistic Regression & VIF Check")
        coef_show = coef_df.copy()
        coef_show["p_value"] = [f"{v:.2e}" for v in coef_show["p_value"]]
        st.dataframe(coef_show, width="stretch", hide_index=True)
    with c_right:
        st.subheader("Manual WoE vs. OptBinning Cross-Check")
        st.dataframe(opt_df, width="stretch", hide_index=True)

# =============================================================================
# TAB 3: Live Applicant Scorer
# =============================================================================
with tab3:
    st.subheader("Live Loan Application Scorer (SR 11-7 Explainable Decision)")
    st.markdown(
        f"Adjust an applicant's profile below to compute their real-time **Scorecard Points** (`Base = {meta['base_points_int']}`), "
        f"**Predicted PD**, **Decision vs Cut-Off (`>= {policy_cutoff}`)**, and point-by-point reason codes."
    )

    with st.form("applicant_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            in_fico = st.slider("FICO Score (Midpoint)", 630, 840, 710, step=5)
            in_rate = st.slider("Offered Interest Rate (%)", 5.3, 28.0, 10.5, step=0.25)
            in_inc = st.number_input("Annual Income ($)", min_value=5000, max_value=500000, value=75000, step=2500)
            in_amnt = st.number_input("Requested Loan Amount ($)", min_value=1000, max_value=40000, value=12000, step=500)
        with f2:
            in_dti = st.slider("Debt-to-Income Ratio (DTI %)", 0.0, 45.0, 14.0, step=0.5)
            in_rutil = st.slider("Revolving Credit Utilization (%)", 0.0, 100.0, 35.0, step=1.0)
            in_inq = st.selectbox("Credit Inquiries (Last 6 Months)", [0, 1, 2, 3, 4], index=0)
        with f3:
            in_home = st.selectbox("Home Ownership", ["MORTGAGE", "OWN", "RENT", "OTHER"], index=0)
            in_purpose = st.selectbox(
                "Loan Purpose",
                [
                    "credit_card", "debt_consolidation", "home_improvement", "major_purchase",
                    "car", "small_business", "medical", "moving", "vacation", "house", "other",
                ],
                index=0,
            )
            in_open_acc = st.slider("Open Credit Accounts", 1, 40, 8)
            in_total_acc = st.slider("Total Credit Accounts (Ever)", 1, 80, 22)

        submitted = st.form_submit_button("Score Application", type="primary")

    total_acc_safe = max(in_total_acc, in_open_acc)
    score_val, pd_val, bd_df = score_single_applicant(
        {
            "int_rate": in_rate,
            "fico_mid": float(in_fico),
            "annual_inc": float(in_inc),
            "loan_amnt": float(in_amnt),
            "dti": float(in_dti),
            "revol_util": float(in_rutil),
            "inq_last_6mths": int(in_inq),
            "home_ownership": in_home,
            "purpose": in_purpose,
            "open_acc": float(in_open_acc),
            "total_acc": float(total_acc_safe),
        },
        specs,
        pts_df,
        coef_df,
        meta,
    )

    decision = "APPROVED ✅" if score_val >= policy_cutoff else "DECLINED ❌"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scorecard Points", f"{score_val}", f"Base {meta['base_points_int']} + {score_val - meta['base_points_int']:+d}")
    m2.metric("Predicted Default Prob (PD)", f"{pd_val*100:.2f}%")
    m3.metric("Policy Decision", decision, f"Cut-off >= {policy_cutoff}")
    m4.metric("Loan-to-Income", f"{in_amnt / max(in_inc, 1):.2f}")

    c_wf, c_tbl = st.columns([1.05, 1.2])
    with c_wf:
        bd_plot = bd_df.sort_values("Points", ascending=True).copy()
        bd_plot["Direction"] = np.where(bd_plot["Points"] >= 0, "Positive", "Negative")
        fig_contrib = px.bar(
            bd_plot,
            x="Points",
            y="Variable",
            orientation="h",
            color="Direction",
            color_discrete_map={"Positive": "#1b7837", "Negative": "#b2182b"},
            title="Score Point Contributions (Relative to Base 544)",
        )
        fig_contrib.update_layout(showlegend=False, height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_contrib, width="stretch")
    with c_tbl:
        st.dataframe(bd_df, width="stretch", hide_index=True, height=380)

# =============================================================================
# TAB 4: OOT Validation, Calibration & PSI
# =============================================================================
with tab4:
    st.subheader("Discrimination, Calibration & Population Stability (DEV vs OOT)")
    st.dataframe(disc_df, width="stretch", hide_index=True)

    roc_data, ks_curve, ks_info = compute_roc_ks_curves()
    v1, v2 = st.columns(2)
    with v1:
        fig_roc = go.Figure()
        for label, d in roc_data.items():
            fig_roc.add_trace(go.Scatter(
                x=d["fpr"], y=d["tpr"], mode="lines",
                name=f"{label}: AUC={d['auc']:.3f}, Gini={d['gini']:.3f}",
                line=dict(width=2.5),
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(title="ROC Curve (DEV vs OOT)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=390, legend=dict(x=0.35, y=0.08))
        st.plotly_chart(fig_roc, width="stretch")

    with v2:
        fig_ks = go.Figure()
        fig_ks.add_trace(go.Scatter(x=ks_curve["pop_pct"], y=ks_curve["cum_bad"], mode="lines", name="Cumulative Bad %", line=dict(color="#b2182b", width=2.5)))
        fig_ks.add_trace(go.Scatter(x=ks_curve["pop_pct"], y=ks_curve["cum_good"], mode="lines", name="Cumulative Good %", line=dict(color="#2b5c8f", width=2.5)))
        fig_ks.add_shape(
            type="line",
            x0=ks_info["ks_pop_pct"], x1=ks_info["ks_pop_pct"],
            y0=ks_info["ks_cum_good"], y1=ks_info["ks_cum_bad"],
            line=dict(color="#1b7837", width=3, dash="dash"),
        )
        fig_ks.update_layout(
            title=f"OOT Kolmogorov-Smirnov (KS = {ks_info['ks_val']:.2f}% at Score {ks_info['ks_score']:.0f})",
            xaxis_title="Population Percentile (Riskiest -> Safest)",
            yaxis_title="Cumulative %",
            height=390,
            legend=dict(x=0.55, y=0.1),
        )
        st.plotly_chart(fig_ks, width="stretch")

    c_cal, c_psi = st.columns(2)
    with c_cal:
        fig_cal = go.Figure()
        for sp, col in [("DEV", "#2b5c8f"), ("OOT", "#d95f02")]:
            sub_c = cal_df[cal_df["split"] == sp]
            fig_cal.add_trace(go.Scatter(x=sub_c["decile"], y=sub_c["pred_pd"] * 100, mode="lines+markers", name=f"{sp} Predicted PD", line=dict(color=col, dash="dash")))
            fig_cal.add_trace(go.Scatter(x=sub_c["decile"], y=sub_c["actual_bad_rate"] * 100, mode="lines+markers", name=f"{sp} Actual Bad Rate", line=dict(color=col, width=2.5)))
        fig_cal.update_layout(title="Decile Calibration (Predicted PD vs Actual Bad Rate)", xaxis_title="Score Decile (1=Riskiest, 10=Safest)", yaxis_title="Default Rate (%)", height=380)
        st.plotly_chart(fig_cal, width="stretch")

    with c_psi:
        fig_csi = px.bar(
            csi_df.sort_values("csi_dev_vs_oot", ascending=True),
            x="csi_dev_vs_oot",
            y="variable",
            orientation="h",
            title=f"Feature CSI (Score PSI = {val_sum['psi_dev_vs_oot']:.4f} | Green < 0.10)",
            labels={"csi_dev_vs_oot": "Characteristic Stability Index (DEV vs OOT)", "variable": ""},
        )
        fig_csi.update_traces(marker_color="#2b5c8f")
        fig_csi.add_vline(x=0.10, line_dash="dash", line_color="#d95f02", annotation_text="Monitor (0.10)")
        fig_csi.add_vline(x=0.25, line_dash="dash", line_color="#b2182b", annotation_text="Shift (0.25)")
        fig_csi.update_layout(height=380)
        st.plotly_chart(fig_csi, width="stretch")

    st.info(
        "🔍 **SR 11-7 Validation Takeaway:** Rank-ordering held strong out-of-time (`OOT Gini = 0.3448`, `KS = 25.10%`) and Score PSI stayed green (`0.0205`). "
        "Because the OOT portfolio bad rate rose from `12.43%` to `14.46%` (+2.03 pp) while `int_rate` CSI entered the amber monitor zone (`0.1361`), "
        "the model needs an **intercept recalibration** rather than a full redevelopment."
    )

# =============================================================================
# TAB 5: Business Cut-Off Policy Simulator
# =============================================================================
with tab5:
    st.subheader(f"Live OOT Credit Policy Simulator (445,596 Loans | Active Cut-Off >= {policy_cutoff})")

    approved = oot_s[oot_s["score_points"] >= policy_cutoff]
    rejected = oot_s[oot_s["score_points"] < policy_cutoff]
    base_bad = float(oot_s["default_flag"].mean())
    total_bad = float(oot_s["default_flag"].sum())

    app_rate = len(approved) / len(oot_s)
    app_bad = float(approved["default_flag"].mean()) if len(approved) > 0 else 0.0
    rej_bad = float(rejected["default_flag"].mean()) if len(rejected) > 0 else 0.0
    def_avoided = float(rejected["default_flag"].sum()) / total_bad if len(rejected) > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Approval Rate", f"{app_rate*100:.2f}%", f"{len(approved):,} loans")
    k2.metric("Approved Bad Rate", f"{app_bad*100:.2f}%", f"{(app_bad - base_bad)*100:+.2f} pp vs 14.46%")
    k3.metric("Rejected Loans", f"{len(rejected):,}", f"{(1 - app_rate)*100:.2f}% declined")
    k4.metric("Rejected Bad Rate", f"{rej_bad*100:.2f}%", "Risk removed")
    k5.metric("Defaults Avoided", f"{def_avoided*100:.2f}%", "of all OOT defaults")

    plot_cut = cutoff_df[cutoff_df["approval_rate_pct"].between(30, 99)].copy()
    fig_cut = make_subplots(specs=[[{"secondary_y": True}]])
    fig_cut.add_trace(
        go.Scatter(
            x=plot_cut["approval_rate_pct"], y=plot_cut["approved_bad_rate_pct"],
            mode="lines+markers", name="Approved Bad Rate (%)", line=dict(color="#2b5c8f", width=3),
        ),
        secondary_y=False,
    )
    fig_cut.add_trace(
        go.Scatter(
            x=plot_cut["approval_rate_pct"], y=plot_cut["defaults_avoided_pct"],
            mode="lines", name="Defaults Avoided (%)", line=dict(color="#1b7837", width=2.5, dash="dash"),
        ),
        secondary_y=True,
    )
    fig_cut.add_trace(
        go.Scatter(
            x=[app_rate * 100], y=[app_bad * 100],
            mode="markers+text", text=[f"Cut-Off {policy_cutoff}"], textposition="top center",
            name="Selected Cut-Off", marker=dict(color="#d95f02", size=14, symbol="star"),
        ),
        secondary_y=False,
    )
    fig_cut.add_hline(y=base_bad * 100, line_dash="dot", line_color="gray", annotation_text="Unfiltered OOT Bad Rate (14.46%)", secondary_y=False)
    fig_cut.update_xaxes(title_text="Approval Rate (%)", autorange="reversed")
    fig_cut.update_yaxes(title_text="Approved Portfolio Bad Rate (%)", secondary_y=False)
    fig_cut.update_yaxes(title_text="Share of Total Defaults Avoided (%)", secondary_y=True)
    fig_cut.update_layout(height=420, legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig_cut, width="stretch")

    st.subheader("Full Cut-Off Strategy Table")
    st.dataframe(cutoff_df, width="stretch", hide_index=True)
    st.download_button(
        "Download Cut-Off Table (CSV)",
        data=cutoff_df.to_csv(index=False).encode("utf-8"),
        file_name="lending_club_cutoff_strategy.csv",
        mime="text/csv",
    )
