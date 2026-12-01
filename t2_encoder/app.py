import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Triage Encoder Router", layout="wide")
st.title("Clinical Triage Encoder Router & Attention Inspector")

DEFAULT_DEPTS = {
    0: "Cardiology",
    1: "Dermatology",
    2: "Gastroenterology",
    3: "General Medicine",
}

repo_id = st.sidebar.text_input(
    "Hugging Face Model Repo ID (username/triage-encoder-router)",
    value="",
).strip()

@st.cache_resource
def load_router_model(hf_repo: str):
    tok = AutoTokenizer.from_pretrained(hf_repo)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        hf_repo,
        output_attentions=True,
        attn_implementation="eager",
    )
    mdl.eval()
    return tok, mdl

if not repo_id:
    st.info("Enter your Hugging Face model repo ID (for example: `your-username/triage-encoder-router`) in the sidebar to begin.")
    st.stop()

try:
    tokenizer, model = load_router_model(repo_id)
except Exception as e:
    st.error(f"Failed to load `{repo_id}`: {e}")
    st.stop()

id2label = {int(k): v for k, v in model.config.id2label.items()} if model.config.id2label else DEFAULT_DEPTS
dept_names = [id2label.get(i, DEFAULT_DEPTS[i]) for i in range(4)]

tab1, tab2 = st.tabs(["Triage Router", "Self-Attention Inspector"])

with tab1:
    st.subheader("Patient Message Triage Router")
    user_msg = st.text_area(
        "Enter a patient message:",
        value="Patient has chest tightness, palpitations, and dizziness.",
        height=110,
    )

    if st.button("Route Patient Message", type="primary"):
        if not user_msg.strip():
            st.warning("Please enter a patient message first.")
        else:
            inputs = tokenizer(user_msg, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_dept = dept_names[pred_idx]
            confidence = float(probs[pred_idx])

            st.success(f"Predicted Department: **{pred_dept}** — Confidence: **{confidence:.2%}**")

            prob_dict = {dept_names[i]: float(probs[i]) for i in range(len(dept_names))}
            st.bar_chart(prob_dict)

with tab2:
    st.subheader("Self-Attention Inspector (All 12 Heads)")
    attn_text = st.text_input(
        "Input text for attention inspection:",
        value="Stomach pain and acid reflux after meals",
    )
    layer_num = st.slider("Select Transformer Layer", min_value=1, max_value=6, value=1)

    if attn_text.strip():
        inputs = tokenizer(attn_text, return_tensors="pt", truncation=True, max_length=128)
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        with torch.no_grad():
            outputs = model(**inputs)
            # outputs.attentions is a tuple of 6 layers; each has shape (batch, heads, seq_len, seq_len)
            layer_attn = outputs.attentions[layer_num - 1][0].cpu().numpy()

        num_heads = layer_attn.shape[0]  # 12 heads
        fig, axes = plt.subplots(3, 4, figsize=(16, 11))
        fig.suptitle(f"Layer {layer_num} Self-Attention Across All {num_heads} Heads", fontsize=14)

        for head_idx in range(num_heads):
            ax = axes[head_idx // 4, head_idx % 4]
            head_matrix = layer_attn[head_idx]
            ax.imshow(head_matrix, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
            ax.set_title(f"Head {head_idx + 1}", fontsize=10)
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(tokens, rotation=90, fontsize=7)
            ax.set_yticklabels(tokens, fontsize=7)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        st.pyplot(fig)
        plt.close(fig)
