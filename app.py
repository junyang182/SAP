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


def build_template(bundle: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{k: bundle["defaults"][k] for k in bundle["feature_vars"]}])


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1160px;
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
        }
        .hero {
            padding: 1.2rem 1.25rem;
            border-radius: 20px;
            border: 1px solid rgba(49, 51, 63, 0.10);
            background: linear-gradient(135deg, rgba(37,99,235,0.06), rgba(16,185,129,0.06));
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            line-height: 1.15;
        }
        .hero p {
            margin: 0;
            color: rgba(49, 51, 63, 0.78);
            font-size: 0.98rem;
        }
        .subnote {
            color: rgba(49, 51, 63, 0.72);
            font-size: 0.93rem;
            margin-top: 0.35rem;
        }
        .result-card {
            border-radius: 20px;
            padding: 1.15rem 1.2rem;
            border: 1px solid rgba(49, 51, 63, 0.12);
            background: white;
            margin-top: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .result-label {
            font-size: 0.9rem;
            color: rgba(49, 51, 63, 0.68);
        }
        .result-value {
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.08;
            margin: 0.15rem 0 0.25rem 0;
        }
        .soft-card {
            border-radius: 16px;
            padding: 0.95rem 1rem;
            border: 1px solid rgba(49, 51, 63, 0.10);
            background: #ffffff;
        }
        .soft-title {
            font-size: 0.95rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .soft-text {
            color: rgba(49, 51, 63, 0.76);
            font-size: 0.92rem;
            line-height: 1.5;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.45rem 0.95rem;
        }
        .stDownloadButton button,
        .stButton button,
        .stForm button {
            border-radius: 12px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def predict_proba_df(bundle: Dict[str, Any], df: pd.DataFrame) -> pd.Series:
    probs = bundle["pipeline"].predict_proba(df[bundle["feature_vars"]])[:, 1]
    return pd.Series(probs, index=df.index, name="Estimated_Risk_Probability")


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
            raise ValueError(f"Column '{col}' has values not supported by this tool: {bad}")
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


def hero_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Infection Risk Calculator</h1>
          <p>
            Enter patient predictor values to obtain an individualized estimated infection risk,
            or upload a batch file for multiple records.
          </p>
          <div class="subnote">
            This online tool is intended to support risk estimation and clinical discussion. It should be interpreted together with clinical judgement.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(prob: float) -> None:
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-label">Estimated infection risk</div>
          <div class="result-value">{prob:.1%}</div>
          <div class="subnote">Higher values indicate higher estimated risk.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(float(prob), 0.0), 1.0))

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Estimated probability", f"{prob:.3f}")
    with c2:
        st.metric("Estimated percentage", f"{prob * 100:.1f}%")


def single_case_section(bundle: Dict[str, Any]) -> None:
    defaults = bundle["defaults"]
    ranges = bundle["feature_ranges"]

    st.markdown("#### Single-patient estimation")
    st.caption("Fill in the predictor values below and click the button once to estimate risk.")

    with st.form("single_case_form"):
        with st.container(border=True):
            st.markdown("**Clinical profile**")
            c1, c2 = st.columns(2)
            with c1:
                subtype = st.selectbox(
                    "Subtype",
                    bundle["category_levels"]["Subtype"],
                    index=bundle["category_levels"]["Subtype"].index(defaults["Subtype"]),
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
        render_result(prob)

        with st.expander("Review entered values"):
            st.dataframe(row, use_container_width=True, hide_index=True)


def batch_section(bundle: Dict[str, Any]) -> None:
    st.markdown("#### Batch prediction")
    st.caption("Upload a CSV or Excel file containing the required predictors. Extra columns can be included and will be retained in the output file.")

    template = build_template(bundle)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download CSV template",
            data=template.to_csv(index=False).encode("utf-8-sig"),
            file_name="risk_input_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Excel template",
            data=to_download_bytes(template, "xlsx"),
            file_name="risk_input_template.xlsx",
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
        out["Estimated_Risk_Probability"] = probs.values
        out["Estimated_Risk_Percent"] = (out["Estimated_Risk_Probability"] * 100).round(2)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Rows processed", f"{len(out)}")
        with c2:
            st.metric("Median estimated risk", f"{out['Estimated_Risk_Probability'].median():.1%}")
        with c3:
            st.metric("Highest estimated risk", f"{out['Estimated_Risk_Probability'].max():.1%}")

        st.success(f"Calculated risk estimates for {len(out)} records.")
        st.dataframe(out.head(20), use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download results (CSV)",
                data=to_download_bytes(out, "csv"),
                file_name="risk_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Download results (Excel)",
                data=to_download_bytes(out, "xlsx"),
                file_name="risk_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    except Exception as e:
        st.error(str(e))


def coding_table(bundle: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for col in bundle["cat_vars"]:
        rows.append({"Variable": col, "Accepted values": ", ".join(map(str, bundle["category_levels"][col]))})
    for col in bundle["num_vars"]:
        r = bundle["feature_ranges"][col]
        rows.append({
            "Variable": col,
            "Accepted values": f"numeric (reference range in development set: {r['min']} to {r['max']})",
        })
    return pd.DataFrame(rows)


def info_section(bundle: Dict[str, Any]) -> None:
    st.markdown("#### Input guide")

    c1, c2 = st.columns([1.15, 0.85])
    with c1:
        with st.container(border=True):
            st.markdown("**Required predictors**")
            st.write(", ".join(bundle["feature_vars"]))
            st.markdown("**Accepted coding**")
            st.dataframe(coding_table(bundle), use_container_width=True, hide_index=True)

    with c2:
        st.markdown(
            """
            <div class="soft-card">
              <div class="soft-title">How to use this tool</div>
              <div class="soft-text">
                1. Enter one patient's predictor values in the first tab, or upload a batch file in the second tab.<br><br>
                2. The tool returns an estimated infection risk probability for each record.<br><br>
                3. Use the result as a decision-support reference together with clinical judgement.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="soft-card">
              <div class="soft-title">Important note</div>
              <div class="soft-text">
                This application focuses on risk estimation. It does not display model-building details or internal validation statistics in the user-facing workflow.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_css()

    if not MODEL_PATH.exists():
        st.error("Model bundle not found. Please add 'sgbt_model_bundle.joblib' to the repository root.")
        st.stop()

    bundle = load_bundle(MODEL_PATH)
    hero_header()

    tab1, tab2, tab3 = st.tabs(["Single patient", "Batch upload", "Input guide"])
    with tab1:
        single_case_section(bundle)
    with tab2:
        batch_section(bundle)
    with tab3:
        info_section(bundle)


if __name__ == "__main__":
    main()
