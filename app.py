
import json
import streamlit as st
import torch
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "sameera123-2026/Disaster-DistilBERT"

st.set_page_config(
    page_title="Disaster AI | 3D Classifier",
    page_icon="🚨",
    layout="wide"
)

# ---------------- 3D DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
    radial-gradient(circle at 15% 10%, #172e69 0%, transparent 35%),
    radial-gradient(circle at 90% 80%, #421c70 0%, transparent 35%),
    linear-gradient(135deg, #070b1b, #101a35 55%, #090d20);
    color: #ffffff;
}

header, footer {visibility: hidden;}

.main .block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HERO 3D */
.hero {
    background: linear-gradient(135deg, #172c59, #273b80, #542a82);
    border: 1px solid rgba(130,180,255,.4);
    border-radius: 25px;
    padding: 40px 35px;
    box-shadow: 0 20px 50px rgba(0,0,0,.5),
                0 0 30px rgba(52,130,255,.25),
                inset 0 1px 1px rgba(255,255,255,.2);
    transform: perspective(1000px) rotateX(2deg);
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 900;
    text-shadow: 0 5px 15px rgba(0,0,0,.5);
}

.hero p {
    color: #d8e5ff;
    font-size: 16px;
}

/* GLASS CARDS */
.glass {
    background: linear-gradient(145deg,
        rgba(38,57,105,.85),
        rgba(18,27,56,.9));
    border: 1px solid rgba(137,180,255,.25);
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 15px 30px rgba(0,0,0,.35),
                inset 0 1px 1px rgba(255,255,255,.12);
    transition: all .3s ease;
}

.glass:hover {
    transform: perspective(900px) translateY(-8px) rotateX(3deg);
    box-shadow: 0 25px 40px rgba(0,0,0,.5),
                0 0 25px rgba(65,145,255,.3);
}

.metric {
    color: #9ecaff;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.big-number {
    color: white;
    font-size: 32px;
    font-weight: 900;
    text-shadow: 0 0 15px #438dff;
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #dceaff;
    margin: 25px 0 15px 0;
    text-shadow: 0 3px 10px #000;
}

/* INPUT */
.stTextArea textarea {
    background: #111d3a !important;
    color: white !important;
    border: 1px solid #4778c8 !important;
    border-radius: 15px !important;
    box-shadow: inset 0 5px 15px rgba(0,0,0,.4);
}

/* BUTTON */
.stButton button {
    background: linear-gradient(135deg, #087cf0, #7c35d8);
    color: white;
    border: 1px solid rgba(255,255,255,.3);
    border-radius: 13px;
    height: 48px;
    font-weight: 800;
    box-shadow: 0 8px 0 #152d64,
                0 12px 25px rgba(36,112,255,.35);
    transition: all .2s ease;
}

.stButton button:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 0 #152d64,
                0 18px 30px rgba(36,112,255,.5);
    color: white;
}

.stButton button:active {
    transform: translateY(4px);
    box-shadow: 0 3px 0 #152d64;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #152347;
    color: white;
    border-radius: 12px;
    border-color: #4778c8;
}

div[data-testid="stMetric"] {
    background: #17284e;
    border: 1px solid #365b9d;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 10px 25px rgba(0,0,0,.3);
}

div[data-testid="stMetricLabel"] {
    color: #a9caff;
}

div[data-testid="stMetricValue"] {
    color: white;
}

.stProgress > div > div {
    background: linear-gradient(90deg,#08c9ff,#8b5cf6);
}

hr {
    border-color: rgba(130,170,255,.2);
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="label_map.json"
    )

    with open(path, "r") as f:
        labels = json.load(f)

    if all(isinstance(v, int) for v in labels.values()):
        id2label = {int(v): k for k, v in labels.items()}
    else:
        id2label = {int(k): v for k, v in labels.items()}

    model.eval()
    return tokenizer, model, id2label


# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <h1>🚨 DISASTER AI CLASSIFIER</h1>
    <p>✦ Intelligent Disaster Situation Report Classification</p>
    <p>Powered by DistilBERT | Deep Learning | PyTorch</p>
</div>
""", unsafe_allow_html=True)


# ---------------- TOP METRICS ----------------

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="glass">
        <div class="metric">AI MODEL</div>
        <div class="big-number">DistilBERT</div>
        <p>Deep Learning NLP</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="glass">
        <div class="metric">CATEGORIES</div>
        <div class="big-number">11</div>
        <p>Disaster Classes</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="glass">
        <div class="metric">TASK</div>
        <div class="big-number">NLP</div>
        <p>Text Classification</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🚨 DISASTER AI")
    st.caption("3D AI Classification Dashboard")
    st.divider()

    st.markdown("### ⚙️ Project Details")
    st.write("**Model:** DistilBERT")
    st.write("**Framework:** PyTorch")
    st.write("**Classes:** 11")
    st.write("**Max Length:** 128")
    st.divider()

    st.markdown("### 🔗 Project Links")
    st.markdown(
        "[Hugging Face Model](https://huggingface.co/sameera123-2026/Disaster-DistilBERT)"
    )
    st.markdown(
        "[GitHub Repository](https://github.com/sameera566/Disaster-Classification)"
    )


# ---------------- DEMO ----------------

st.markdown('<div class="section-title">🧪 TRY LIVE DEMO</div>',
            unsafe_allow_html=True)

examples = {
    "Deaths and Missing Persons":
        "Two people died after a flash flood.",
    "Housing and Building Damage":
        "Several houses were completely destroyed by heavy rain.",
    "Road and Transport Damage":
        "Several roads were blocked due to landslides.",
    "Relief Items and Camps":
        "Camps established for IDPs with medical facilities."
}

selected = st.selectbox("Select a demo report", list(examples.keys()))

if st.button("📥 Load Demo Text"):
    st.session_state["report"] = examples[selected]


# ---------------- INPUT ----------------

st.markdown('<div class="section-title">📝 ENTER DISASTER REPORT</div>',
            unsafe_allow_html=True)

report = st.text_area(
    "Disaster Situation Report",
    key="report",
    height=150,
    placeholder="Enter your disaster report here..."
)

classify = st.button("🚀 ANALYZE DISASTER REPORT", use_container_width=True)


# ---------------- PREDICTION ----------------

if classify:

    if not report.strip():
        st.warning("Please enter a disaster report.")

    else:
        try:
            with st.spinner("⚡ AI is analyzing your report..."):

                tokenizer, model, id2label = load_model()

                inputs = tokenizer(
                    report,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=128
                )

                with torch.no_grad():
                    outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1)[0]

                top_values, top_indices = torch.topk(
                    probs, min(3, len(probs))
                )

                category = id2label[top_indices[0].item()]
                confidence = top_values[0].item() * 100

            st.markdown("---")
            st.markdown(
                '<div class="section-title">🎯 AI PREDICTION RESULT</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="glass">
                <div class="metric">PREDICTED DISASTER CATEGORY</div>
                <h2 style="color:#72baff; font-size:29px;">
                    🎯 {category}
                </h2>
                <div class="metric">MODEL CONFIDENCE</div>
                <div class="big-number">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(float(top_values[0].item()))

            st.markdown(
                '<div class="section-title">🏆 TOP 3 PREDICTIONS</div>',
                unsafe_allow_html=True
            )

            data = []

            for value, index in zip(
                top_values.tolist(), top_indices.tolist()
            ):
                data.append({
                    "Disaster Category": id2label[index],
                    "Confidence (%)": round(value * 100, 2)
                })

            df = pd.DataFrame(data)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                df.set_index("Disaster Category")
            )

            st.info(
                "⚠️ AI predictions require human verification. "
                "Do not use this model as the sole basis for emergency decisions."
            )

        except Exception as e:
            st.error("Model loading or prediction failed.")
            st.exception(e)


# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:20px;">
    <h3 style="color:#9bcaff;">🚨 DISASTER AI CLASSIFIER</h3>
    <p style="color:#a8b9d8;">
        CS-454 Deep Learning Final Project<br>
        Powered by DistilBERT & Streamlit
    </p>
</div>
""", unsafe_allow_html=True)

