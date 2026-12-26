"""Dark-mode-safe Streamlit UI for ScamShield-ML."""

from __future__ import annotations

import os

import httpx
import streamlit as st


def _get_setting(key: str, default: str = "") -> str:
    """Read config from environment first, then Streamlit Cloud secrets."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, default)).strip()
    except Exception:
        return default


API_URL = _get_setting("SCAMSHIELD_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = _get_setting("SCAMSHIELD_API_KEY", "")

st.set_page_config(page_title="ScamShield-ML", page_icon="🛡️", layout="wide")

st.title("ScamShield-ML — Phishing & Scam Triage")
st.caption(
    "Cascade ML pipeline: L1 Rules → L2 XGBoost → L3 Lazy INT8 ONNX Transformer → "
    "FAISS Similarity + SHAP + Optional Gemini Brief"
)

EXAMPLES = {
    "Phishing OTP lure": (
        "URGENT: Your bank account is suspended. Verify your identity within 24 hours "
        "and share your OTP at http://198.51.100.42/verify"
    ),
    "Suspicious short link": (
        "Congratulations! You won a $1,000 gift card. Claim your prize now at https://bit.ly/3xFake"
    ),
    "Legitimate message": (
        "Hey, are we still meeting at 5 PM near the library to review the DBMS notes?"
    ),
}

with st.sidebar:
    st.subheader("API Connection")
    api_url = st.text_input("Backend URL", value=API_URL)
    include_shap = st.checkbox("Include SHAP top-5 drivers", value=True)
    include_brief = st.checkbox("Include Gemini analyst brief", value=False)
    session_id = st.text_input("Optional session ID (multi-message)", value="")
    if st.button("Check /health"):
        try:
            resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=5.0)
            st.json(resp.json())
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

col_pick = st.columns(len(EXAMPLES))
selected_text = ""
for col, (label, sample) in zip(col_pick, EXAMPLES.items(), strict=False):
    if col.button(label, use_container_width=True):
        st.session_state["draft_text"] = sample

text = st.text_area(
    "Paste an SMS or email message to analyze",
    value=st.session_state.get("draft_text", selected_text),
    height=130,
)

if st.button("Analyze Message", type="primary", disabled=not text.strip()):
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    endpoint = (
        f"{api_url.rstrip('/')}/v1/session/{session_id.strip()}/classify"
        if session_id.strip()
        else f"{api_url.rstrip('/')}/v1/classify"
    )
    payload = {
        "text": text,
        "include_shap": include_shap,
        "include_brief": include_brief,
    }
    try:
        resp = httpx.post(endpoint, json=payload, headers=headers, timeout=30.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        with st.container(border=True):
            st.metric("Verdict", data["verdict"])
    with m2:
        with st.container(border=True):
            st.metric("Risk Score", f"{data['final_score']:.3f}")
    with m3:
        with st.container(border=True):
            st.metric("Cascade Route", data["route_taken"])
    with m4:
        with st.container(border=True):
            st.metric("Latency", f"{data['latency_ms']:.1f} ms")

    st.progress(min(1.0, max(0.0, float(data["final_score"]))))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Stage Scores & Signals")
            st.write(
                f"**XGBoost:** `{data.get('xgb_score')}` | "
                f"**ONNX Transformer:** `{data.get('transformer_score')}` "
                f"(invoked: `{data['used_transformer']}`) | "
                f"**FAISS bonus:** `{data.get('faiss_bonus')}`"
            )
            if data.get("signals"):
                st.write("**Triggered signals:** " + ", ".join(f"`{s}`" for s in data["signals"]))
            if data.get("escalation_reasons"):
                st.warning("Session escalation: " + ", ".join(data["escalation_reasons"]))

        if data.get("shap_top5"):
            with st.container(border=True):
                st.subheader("Top-5 SHAP Drivers")
                lines = ["| Feature | Value | Contribution |", "| --- | ---: | ---: |"]
                for row in data["shap_top5"]:
                    lines.append(f"| `{row['feature']}` | {row['value']} | {row['contribution']} |")
                st.markdown("\n".join(lines))

    with right:
        with st.container(border=True):
            st.subheader("Nearest Known Scam Templates (FAISS)")
            matches = data.get("similar_matches") or []
            if not matches:
                st.caption("No FAISS index hits (fast-exit L1 or index not loaded).")
            else:
                for m in matches:
                    st.write(
                        f"- **{m['match_strength'].upper()}** (`sim={m['similarity']}`, "
                        f"`{m['source']}`): {m['preview']}"
                    )

        if data.get("analyst_brief"):
            brief = data["analyst_brief"]
            with st.container(border=True):
                st.subheader(f"Gemini Analyst Brief ({brief['risk_level']})")
                st.write(brief["summary"])
                st.write(f"**Action:** {brief['recommended_action']}")
                for pt in brief.get("evidence_points", []):
                    st.write(f"- {pt}")
