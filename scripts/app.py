# app.py
import streamlit as st
import tempfile
import numpy as np
from PIL import Image

from inference import load_model, predict  # unchanged

# ---- Page setup ----
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
st.title("📰 Multimodal Fake News Detector")
st.caption("Upload an image and enter the news text. The model predicts REAL vs FAKE with confidence.")

# ---- Cache model load so it doesn't reload every run ----
@st.cache_resource(show_spinner=False)
def _load_model():
    return load_model()  # uses your inference.py

model = _load_model()

# ---- Inputs (side-by-side) ----
left, right = st.columns(2)
with left:
    text_input = st.text_area("📝 News text", height=150, placeholder="Paste the headline or short description...")
with right:
    image_file = st.file_uploader("🖼️ Related image", type=["jpg", "jpeg", "png"])

# ---- Predict button ----
if st.button("Predict"):
    if not text_input or not image_file:
        st.warning("Please provide both text and image before predicting.")
    else:
        # Save uploaded image to a temp file path (predict expects a file path)
        suffix = "." + image_file.name.split(".")[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(image_file.getbuffer())
            img_path = tmp.name

        try:
            # Call your existing inference function (returns [prob_real, prob_fake])
            probs = predict(text_input, img_path, model)
            pred_idx = int(np.argmax(probs))
            label = "Real" if pred_idx == 0 else "Fake"
            confidence = float(probs[pred_idx]) * 100.0

            # ---- Display nicely ----
            c1, c2 = st.columns(2)

            with c1:
                st.image(Image.open(img_path), caption="Uploaded image", use_column_width=True)

            with c2:
                color = "#22c55e" if label == "Real" else "#ef4444"
                st.markdown(
                    f"""
                    <div style="padding:1rem;border-radius:12px;border:1px solid #eee;">
                        <div style="font-size:22px;margin-bottom:0.25rem;">Prediction</div>
                        <div style="font-size:36px;font-weight:700;color:{color};">{label}</div>
                        <div style="margin-top:0.75rem;">Confidence</div>
                        <div style="font-size:22px;font-weight:700;">{confidence:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(confidence / 100.0)

            # Keep a small history table (optional, stays this session)
            if "history" not in st.session_state:
                st.session_state["history"] = []
            st.session_state["history"].append({
                "text": (text_input[:60] + "…") if len(text_input) > 60 else text_input,
                "prediction": label,
                "confidence": f"{confidence:.2f}%"
            })

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ---- History (optional) ----
if st.session_state.get("history"):
    st.subheader("Recent predictions")
    st.table(st.session_state["history"])
