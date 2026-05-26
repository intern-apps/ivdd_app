"""
IVDD Risk Prediction - Streamlit Frontend (Single Prediction)
"""

import streamlit as st
import requests
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:6000"

st.set_page_config(
    page_title="IVDD Risk Predictor",
    page_icon="🐾",
    layout="wide",
)

st.markdown("""
<style>
    .risk-low    { background:#dcfce7; color:#166534; padding:8px 18px; border-radius:8px; font-weight:700; font-size:1.2rem; }
    .risk-medium { background:#fef9c3; color:#854d0e; padding:8px 18px; border-radius:8px; font-weight:700; font-size:1.2rem; }
    .risk-high   { background:#fee2e2; color:#991b1b; padding:8px 18px; border-radius:8px; font-weight:700; font-size:1.2rem; }
</style>
""", unsafe_allow_html=True)

RISK_PALETTE = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}

# ── Backend check ─────────────────────────────────────────────────────────────
def check_backend():
    try:
        return requests.get(f"{API_BASE}/health", timeout=3).ok
    except Exception:
        return False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🐾 IVDD Risk Predictor")
    st.caption("Intervertebral Disc Disease\nCanine Spine Risk Assessment")
    st.divider()
    if check_backend():
        st.success("✅ Backend connected")
    else:
        st.error(f"❌ Cannot reach {API_BASE}")
        st.code("python app.py", language="bash")
    st.divider()
    st.caption("Model: RandomForestClassifier\n400 estimators · Classes: Low / Medium / High")

if not check_backend():
    st.warning("⚠️ Start the Flask server (`python app.py`) and refresh.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
st.header("🔬 IVDD Single Disc Prediction")
st.caption("Enter disc-level features to get a risk classification.")

with st.form("predict_form"):
    st.subheader("Patient Metadata")
    mc1, mc2, mc3, mc4 = st.columns(4)
    dog_id     = mc1.text_input("Dog ID", value="DOG_NEW")
    disc_level = mc2.selectbox("Disc Level", ["T11-12","T12-13","T13-L1","L1-2","L2-3","L3-4","L4-5","L5-6","L6-7"])
    breed      = mc3.text_input("Breed", value="Mixed")
    sex        = mc4.selectbox("Sex", ["M", "F", "MN", "FS"])

    st.subheader("Imaging Features")
    ic1, ic2, ic3, ic4, ic5 = st.columns(5)
    disc_height_index = ic1.number_input("Disc Height Index",  min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    t2_signal_score   = ic2.number_input("T2 Signal Score",    min_value=0.0, max_value=1.0, value=0.50, step=0.01)
    texture_entropy   = ic3.number_input("Texture Entropy",    min_value=0.0, max_value=5.0, value=2.50, step=0.05)
    bulge_prob        = ic4.number_input("Bulge Probability",  min_value=0.0, max_value=1.0, value=0.30, step=0.01)
    endplate_proxy    = ic5.number_input("Endplate Proxy",     min_value=0.0, max_value=1.0, value=0.20, step=0.01)

    st.subheader("Risk Sub-scores")
    rc1, rc2, rc3 = st.columns(3)
    genetic_risk_score   = rc1.number_input("Genetic Risk Score",   min_value=0.0, max_value=1.0, value=0.40, step=0.01)
    mechanism_risk_score = rc2.number_input("Mechanism Risk Score", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    imaging_risk_score   = rc3.number_input("Imaging Risk Score",   min_value=0.0, max_value=1.0, value=0.45, step=0.01)

    st.subheader("Patient Characteristics")
    pc1, pc2, pc3, pc4 = st.columns(4)
    CDDY_FGF4_CFA12_copies = pc1.number_input("CDDY/FGF4 Copies",   min_value=0,   max_value=2,    value=1,    step=1)
    breed_genetic_prior    = pc2.number_input("Breed Genetic Prior", min_value=0.0, max_value=1.0,  value=0.30, step=0.01)
    age_months             = pc3.number_input("Age (months)",        min_value=1,   max_value=240,  value=48,   step=1)
    weight_kg              = pc4.number_input("Weight (kg)",         min_value=1.0, max_value=80.0, value=10.0, step=0.1)

    submitted = st.form_submit_button("🔍 Predict Risk", use_container_width=True, type="primary")

if submitted:
    payload = {
        "dog_id": dog_id, "disc_level": disc_level, "breed": breed, "sex": sex,
        "disc_height_index": disc_height_index,
        "t2_signal_score": t2_signal_score,
        "texture_entropy": texture_entropy,
        "bulge_prob": bulge_prob,
        "endplate_proxy": endplate_proxy,
        "genetic_risk_score": genetic_risk_score,
        "mechanism_risk_score": mechanism_risk_score,
        "imaging_risk_score": imaging_risk_score,
        "CDDY_FGF4_CFA12_copies": CDDY_FGF4_CFA12_copies,
        "breed_genetic_prior": breed_genetic_prior,
        "age_months": age_months,
        "weight_kg": weight_kg,
    }
    with st.spinner("Running prediction…"):
        r = requests.post(f"{API_BASE}/predict", json=payload, timeout=10)
        result = r.json() if r.ok else {"error": r.text}

    if "error" in result:
        st.error(f"Prediction failed: {result['error']}")
    else:
        tier  = result["risk_tier"]
        probs = result["probabilities"]

        st.divider()
        col_result, col_chart = st.columns([1, 2])

        with col_result:
            st.markdown(f"### Result")
            st.markdown(f'<span class="risk-{tier.lower()}">{tier} Risk</span>', unsafe_allow_html=True)
            st.write("")
            for label, prob in probs.items():
                st.metric(f"{label} Risk Probability", f"{prob*100:.1f}%")

        with col_chart:
            fig = go.Figure(go.Bar(
                x=list(probs.keys()),
                y=list(probs.values()),
                marker_color=[RISK_PALETTE[k] for k in probs],
                text=[f"{v*100:.1f}%" for v in probs.values()],
                textposition="auto",
            ))
            fig.update_layout(
                title="Risk Probability Breakdown",
                yaxis_title="Probability",
                yaxis_range=[0, 1],
                height=300,
                margin=dict(t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)