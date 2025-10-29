import streamlit as st
import pandas as pd
import joblib
import os
import tempfile
import sys

# --- Ensure src is in path ---
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from data_utils import extract_resume_text
    from preprocessing import clean_text
except ImportError as e:
    st.error(f"Error loading local utilities. Ensure you run this script from the project root. Error: {e}")
    st.stop()

# --- Model Path ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'resume_classifier.joblib')

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(f"Model not found at {MODEL_PATH}. Run src/train.py first.")
        st.stop()

# --- Streamlit UI ---
st.set_page_config(page_title="Resume Role Classifier", layout="wide")
st.title("🤖 AI Resume Role Classifier")
st.markdown("Upload a candidate's resume (.pdf, .docx, .txt) to predict the job role.")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload Resume File", 
    type=['pdf', 'docx', 'txt'], 
    help="Supported formats: PDF, DOCX, TXT"
)

resume_text = ""
if uploaded_file:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tfile:
            tfile.write(uploaded_file.getbuffer())
            temp_path = tfile.name

        resume_text = extract_resume_text(temp_path)

        if not resume_text.strip():
            st.warning("Could not extract text from the file.")
        else:
            st.subheader("Extracted Text Preview")
            preview = resume_text[:1000] + ("..." if len(resume_text) > 1000 else "")
            st.code(preview, language='text')

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

# --- Predict from file or manual text input ---
manual_text = st.text_area("Or paste resume text here:", value=resume_text)

if st.button("Predict Role") and manual_text.strip():
    cleaned_text = clean_text(manual_text)
    pred_label = model.predict([cleaned_text])[0]
    st.success(f"✅ **Predicted Job Role:** {pred_label}")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned_text])[0]
        classes = model.classes_
        prob_df = pd.DataFrame({'Role': classes, 'Confidence': probs}).sort_values(by='Confidence', ascending=False)
        st.subheader("Top 5 Confidence Scores")
        st.dataframe(prob_df.head(5).style.format({"Confidence": "{:.2%}"}), use_container_width=True, hide_index=True)
