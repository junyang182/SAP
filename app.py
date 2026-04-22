from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SGBT Infection Risk Calculator",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path("sgbt_model_bundle.joblib")


@st.cache_resource(show_spinner=False)
def load_bundle(model_path: str | Path = MODEL_PATH) -> Dict[str, Any]:
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def build_template(bundle: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{k: bundle["defaults"][k] for k in bundle["feature_vars"]}])


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        .hero {
            padding: 1.35rem 1.45rem;
            border: 1px solid rgba(49, 51, 63, 0.12);
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(37,99,235,0.05), rgba(16,185,129,0.05));
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0 0 0.3rem 0;
            font-size: 2rem;
            line-height: 1.2;
        }
        .hero p {
            margin: 0;
            color: rgba(49, 51, 63, 0.78);
            font-size: 0.98rem;
        }
        .mini-card {
            border: 1px solid rgba(49, 51, 63, 0.12);
            border-radius: 16px;
            padding: 0.9rem 1rem;
            background: white;
            min-height: 92px;
        }
        .mini-label {
            color: rgba(49, 51, 63, 0.65);
            font-size: 0.82rem;
            margin-bottom: 0.35rem;
        }
        .mini-value {
            font-size: 1.25rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .result-card {
            border-radius: 18px;
            padding: 1.1rem 1.2rem;
            border: 1px solid rgba(49, 51, 63, 0.12);
            background: #ffffff;
            margin-bottom: 0.5rem;
        }
        .result-risk {
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.05;
            margin: 0.15rem 0 0.35rem 0;
        }
        .result-subtle {
            color: rgba(49, 51, 63, 0.68);
            font-size: 0.92rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .status-high {
            background: rgba(239,68,68,0.12);
            color: rgb(185, 28, 28);
        }
        .status-low {
            background: rgba(16,185,129,0.14);
            color: rgb(6, 95, 70);
        }
        .section-note {
            color: rgba(49, 51, 63, 0.72);
            font-size: 0.92rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.45rem 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def predict_proba_df(bundle: Dict[str, Any], df: pd.DataFrame) -> pd.Series:
    probs = bundle["pipeline"].predict_proba(df[bundle["feature_vars"]])[:, 1]
    return pd.Series(probs, index=df.index, name="Predicted_Probability")


def validate_and_prepare_input(df: pd.DataFrame, bundle: Dict[str, Any]) -> pd.DataFrame:
    required = bundle["feature_vars"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[required].copy()

    for col in bundle["cat_vars"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        allowed = set(bundle["category_levels"][col])
        bad = sorted(set(out[col].dropna().astype(int).unique()) - allowed)
        if bad:
            raise ValueError(f"Column '{col}' has values not seen in training data: {bad}")
        out[col] = out[col].astype("Int64")

    for col in bundle["num_vars"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if out.isna().any().any():
        bad_cols = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Some required values are empty or invalid in columns: {bad_cols}")

    return out


def to_download_bytes(df: pd.DataFrame, ext: str) -> bytes:
    if ext == "csv":
        return df.to_csv(index=False).encode("utf-8-sig")
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="predictions")
    return bio.getvalue()


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    help_html = f"<div class='result-subtle'>{help_text}</div>" if help_text else ""
    st.markdown(
        f"""
        <div class="mini-card">
          <div class="mini-label">{label}</div>
          <div class="mini-value">{value}</div>
          {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero_header(bundle: Dict[str, Any]) -> None:
    metrics = bundle.get("training_metrics", {})
    test = metrics.get("test", {})
    st.markdown(
        """
        <div class="hero">
          <h1>SGBT Infection Risk Calculator</h1>
          <p>
            A web-based clinical decision-support tool for individualized infection risk estimation.
            Enter predictor values for a single patient or upload a batch file to generate risk probabilities.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Predictors", str(len(bundle["feature_vars"])), "Structured clinical and laboratory inputs")
    with c2:
        metric_card("Classification threshold", f"{bundle['threshold']:.2f}", "Used only for binary classification")
    with c3:
        auc_text = f"{test.get('auc', float('nan')):.3f}" if test else "—"
        metric_card("Internal test AUC", auc_text, "Validation summary from the exported model bundle")

    st.info(
        "This calculator is intended for risk estimation support. Predictions should be interpreted together with clinical judgement, data quality, and the model's intended-use population."
    )


def render_result(prob: float, threshold: float) -> None:
    pred_class = int(prob >= threshold)
    status_class = "status-high" if pred_class == 1 else "status-low"
    status_text = "At or above threshold" if pred_class == 1 else "Below threshold"

    st.markdown(
        f"""
        <div class="result-card">
          <div class="mini-label">Predicted infection risk</div>
          <div class="result-risk">{prob:.1%}</div>
          <div style="margin-bottom:0.55rem;"><span class="status-pill {status_class}">{status_text}</span></div>
          <div class="result-subtle">Binary classification threshold: {threshold:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(float(prob), 0.0), 1.0))

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Predicted probability", f"{prob:.3f}")
    with c2:
        st.metric("Predicted class", str(pred_class))


def single_case_section(bundle: Dict[str, Any]) -> None:
    defaults = bundle["defaults"]
    ranges = bundle["feature_ranges"]

    st.markdown("#### Single-patient estimation")
    st.markdown(
        "<div class='section-note'>Enter the predictor values below and submit once to obtain an individualized risk probability.</div>",
        unsafe_allow_html=True,
    )

    with st.form("single_case_form"):
        with st.container(border=True):
            st.markdown("**Clinical profile**")
            c1, c2 = st.columns(2)
            with c1:
                subtype = st.selectbox(
                    "Subtype",
                    bundle["category_levels"]["Subtype"],
                    index=bundle["category_levels"]["Subtype"].index(defaults["Subtype"]),
                    help="Use the same coding as in model development.",
                )
                adl = st.selectbox(
                    "ADL",
                    bundle["category_levels"]["ADL"],
                    index=bundle["category_levels"]["ADL"].index(defaults["ADL"]),
                )
            with c2:
                gcs = st.selectbox(
                    "GCS",
                    bundle["category_levels"]["GCS"],
                    index=bundle["category_levels"]["GCS"].index(defaults["GCS"]),
                )
                nihss = st.selectbox(
                    "NIHSS",
                    bundle["category_levels"]["NIHSS"],
                    index=bundle["category_levels"]["NIHSS"].index(defaults["NIHSS"]),
                )

        with st.container(border=True):
            st.markdown("**Laboratory profile**")
            c1, c2, c3 = st.columns(3)
            with c1:
                fib = st.number_input(
                    "FIB",
                    min_value=float(ranges["FIB"]["min"]),
                    max_value=float(ranges["FIB"]["max"]),
                    value=float(defaults["FIB"]),
                    step=0.01,
                    format="%.2f",
                )
                ddimer = st.number_input(
                    "Ddimer",
                    min_value=float(ranges["Ddimer"]["min"]),
                    max_value=float(ranges["Ddimer"]["max"]),
                    value=float(defaults["Ddimer"]),
                    step=0.01,
                    format="%.2f",
                )
            with c2:
                crp = st.number_input(
                    "CRP",
                    min_value=float(ranges["CRP"]["min"]),
                    max_value=float(ranges["CRP"]["max"]),
                    value=float(defaults["CRP"]),
                    step=0.01,
                    format="%.2f",
                )
                ua = st.number_input(
                    "UA",
                    min_value=float(ranges["UA"]["min"]),
                    max_value=float(ranges["UA"]["max"]),
                    value=float(defaults["UA"]),
                    step=1.0,
                    format="%.0f",
                )
            with c3:
                tg = st.number_input(
                    "TG",
                    min_value=float(ranges["TG"]["min"]),
                    max_value=float(ranges["TG"]["max"]),
                    value=float(defaults["TG"]),
                    step=0.01,
                    format="%.2f",
                )
                hcy = st.number_input(
                    "Hcy",
                    min_value=float(ranges["Hcy"]["min"]),
                    max_value=float(ranges["Hcy"]["max"]),
                    value=float(defaults["Hcy"]),
                    step=0.01,
                    format="%.2f",
                )

        submitted = st.form_submit_button("Estimate risk", use_container_width=True)

    if submitted:
        row = pd.DataFrame([
            {
                "Subtype": subtype,
                "ADL": adl,
                "GCS": gcs,
                "NIHSS": nihss,
                "FIB": fib,
                "Ddimer": ddimer,
                "CRP": crp,
                "UA": ua,
                "TG": tg,
                "Hcy": hcy,
            }
        ])
        prob = float(predict_proba_df(bundle, row).iloc[0])
        render_result(prob, bundle["threshold"])

        with st.expander("Review entered values"):
            st.dataframe(row, use_container_width=True, hide_index=True)


def batch_section(bundle: Dict[str, Any]) -> None:
    st.markdown("#### Batch prediction")
    st.markdown(
        "<div class='section-note'>Upload a CSV or Excel file containing the required predictors. Extra columns are allowed and will be preserved in the output.</div>",
        unsafe_allow_html=True,
    )

    template = build_template(bundle)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download CSV template",
            data=template.to_csv(index=False).encode("utf-8-sig"),
            file_name="sgbt_input_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Excel template",
            data=to_download_bytes(template, "xlsx"),
            file_name="sgbt_input_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        return

    try:
        if uploaded.name.lower().endswith(".csv"):
            raw = pd.read_csv(uploaded)
        else:
            raw = pd.read_excel(uploaded)

        prepared = validate_and_prepare_input(raw, bundle)
        probs = predict_proba_df(bundle, prepared)
        out = raw.copy()
        out["Predicted_Probability"] = probs.values
        out["Predicted_Class"] = (out["Predicted_Probability"] >= bundle["threshold"]).astype(int)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Rows processed", f"{len(out)}")
        with c2:
            st.metric("Median predicted risk", f"{out['Predicted_Probability'].median():.1%}")
        with c3:
            st.metric("Predicted positive", f"{int(out['Predicted_Class'].sum())}")

        st.success(f"Generated predictions for {len(out)} rows.")
        st.dataframe(out.head(20), use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download results (CSV)",
                data=to_download_bytes(out, "csv"),
                file_name="sgbt_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download results (Excel)",
                data=to_download_bytes(out, "xlsx"),
                file_name="sgbt_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    except Exception as e:
        st.error(str(e))


def coding_table(bundle: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for col in bundle["cat_vars"]:
        rows.append({"Variable": col, "Allowed coding": ", ".join(map(str, bundle["category_levels"][col]))})
    for col in bundle["num_vars"]:
        r = bundle["feature_ranges"][col]
        rows.append({
            "Variable": col,
            "Allowed coding": f"numeric (development range: {r['min']} to {r['max']})",
        })
    return pd.DataFrame(rows)


def model_details_section(bundle: Dict[str, Any]) -> None:
    metrics = bundle.get("training_metrics", {})
    dev = metrics.get("development", {})
    test = metrics.get("test", {})

    st.markdown("#### Model details")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        with st.container(border=True):
            st.markdown("**Included predictors**")
            st.write(", ".join(bundle["feature_vars"]))
            st.markdown("**Required coding**")
            st.dataframe(coding_table(bundle), use_container_width=True, hide_index=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Validation summary**")
            st.metric("Internal test AUC", f"{test.get('auc', float('nan')):.3f}")
            st.metric("Internal test accuracy", f"{test.get('accuracy', float('nan')):.3f}")
            st.metric("Internal test log loss", f"{test.get('log_loss', float('nan')):.3f}")
            st.caption(f"Best number of estimators: {bundle.get('best_n_estimators', '—')}")

    with st.expander("Methodological notes"):
        st.markdown(
            """
            - This web application loads a pre-trained model bundle and returns a predicted probability for the positive class.
            - The binary class shown in the interface uses the stored classification threshold.
            - Categorical predictors must use the same coding as the model development dataset.
            - This tool is intended for decision support and research demonstration; it should not replace clinician review or external validation in the target setting.
            """
        )

    with st.expander("Model defaults used in the input template"):
        defaults_df = pd.DataFrame(
            [{"Variable": k, "Default": v} for k, v in bundle["defaults"].items()]
        )
        st.dataframe(defaults_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_css()

    if not MODEL_PATH.exists():
        st.error("Model bundle not found. Please add 'sgbt_model_bundle.joblib' to the repository root.")
        st.stop()

    bundle = load_bundle(MODEL_PATH)
    hero_header(bundle)

    tab1, tab2, tab3 = st.tabs(["Single patient", "Batch upload", "Model details"])
    with tab1:
        single_case_section(bundle)
    with tab2:
        batch_section(bundle)
    with tab3:
        model_details_section(bundle)


if __name__ == "__main__":
    main()
