
import json
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download

MODEL_ID = "sameera123-2026/Disaster-DistilBERT"

st.set_page_config(
    page_title="Disaster Report Classifier",
    page_icon="🚨",
    layout="centered"
)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    label_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="label_map.json"
    )

    with open(label_path, "r") as file:
        labels = json.load(file)

    if all(isinstance(v, int) for v in labels.values()):
        id2label = {int(v): k for k, v in labels.items()}
    else:
        id2label = {int(k): v for k, v in labels.items()}

    model.eval()
    return tokenizer, model, id2label


st.title("🚨 Disaster Situation Report Classifier")

st.write(
    "An AI-based system using DistilBERT to classify "
    "disaster reports into 11 categories."
)

st.divider()

report = st.text_area(
    "Enter Disaster Situation Report",
    placeholder="Example: Two people died after a flash flood.",
    height=150
)

if st.button("Classify Report", type="primary"):
    if not report.strip():
        st.warning("Please enter a disaster report.")
    else:
        try:
            with st.spinner("Analyzing report..."):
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
                    probabilities = torch.softmax(
                        outputs.logits, dim=1
                    )
                    confidence, prediction = torch.max(
                        probabilities, dim=1
                    )

                category = id2label[prediction.item()]
                score = confidence.item() * 100

            st.success("Prediction: " + category)
            st.metric("Confidence", f"{score:.2f}%")

            st.caption(
                "This is an AI prediction and should not be used "
                "as the sole basis for emergency decisions."
            )

        except Exception as e:
            st.error("Unable to load or run the model.")
            st.exception(e)
