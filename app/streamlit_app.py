import streamlit as st
import pandas as pd
import joblib
import os
import tempfile
import sys
import altair as alt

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

# --- Streamlit Page Config ---
st.set_page_config(page_title="AI Resume Classifier", layout="wide", initial_sidebar_state="collapsed")

# --- Enhanced Custom Styling ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    .main > div {
        background: white;
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem auto;
        max-width: 1200px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    .header-container {
        text-align: center;
        padding: 2rem 0;
        border-bottom: 2px solid #f1f5f9;
        margin-bottom: 2rem;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #64748b;
        font-size: 1.1rem;
        font-weight: 400;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        margin: 2rem 0;
        animation: slideIn 0.5s ease-out;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .prediction-label {
        font-size: 1rem;
        font-weight: 500;
        opacity: 0.9;
        margin-bottom: 0.5rem;
    }
    
    .prediction-role {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }
    
    
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #ffff;
        margin-bottom: 1rem;
    }
    
    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    .stTextArea textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    div[data-testid="stExpander"] {
        background: white;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    
    .uploadedFile {
        background: white !important;
        border-radius: 12px !important;
    }
    
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
    <div class='header-container'>
        <div class='main-title'>🎯 AI Resume Classifier</div>
        <div class='subtitle'>Intelligent role prediction powered by machine learning</div>
    </div>
""", unsafe_allow_html=True)

# --- Load Model ---
model = load_model()

# --- Upload Section ---
st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "📄 Upload Resume",
    type=['pdf', 'docx', 'txt'],
    help="Drag and drop or click to browse • Supports PDF, DOCX, and TXT files"
)
st.markdown("</div>", unsafe_allow_html=True)

resume_text = ""
if uploaded_file:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tfile:
            tfile.write(uploaded_file.getbuffer())
            temp_path = tfile.name

        resume_text = extract_resume_text(temp_path)

        if not resume_text.strip():
            st.warning("⚠️ Could not extract text from the uploaded file.")

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

# --- Manual Input ---
st.markdown("<div style='margin: 2rem 0;'>", unsafe_allow_html=True)
manual_text = st.text_area(
    "✍️ Or paste resume text directly",
    value=resume_text,
    height=180,
    placeholder="Paste the resume content here..."
)
st.markdown("</div>", unsafe_allow_html=True)

# --- Predict Button ---
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🚀 Analyze Resume")

if predict_button:
    if not manual_text.strip():
        st.warning("⚠️ Please upload a resume or enter text to analyze.")
    else:
        with st.spinner("🔄 Analyzing resume..."):
            cleaned_text = clean_text(manual_text)
            pred_label = model.predict([cleaned_text])[0]

            st.markdown(
                f"""
                <div class='prediction-card'>
                    <div class='prediction-label'>Predicted Job Role</div>
                    <div class='prediction-role'>{pred_label}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # --- Confidence Scores ---
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([cleaned_text])[0]
                classes = model.classes_
                prob_df = pd.DataFrame({'Role': classes, 'Confidence': probs}).sort_values(by='Confidence', ascending=False)
                top5 = prob_df.head(5)

                st.markdown("<div class='confidence-section'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>📊 Confidence Analysis</div>", unsafe_allow_html=True)

                # Enhanced Bar Chart
                chart = (
                    alt.Chart(top5)
                    .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
                    .encode(
                        x=alt.X('Confidence:Q', axis=alt.Axis(format='%', title='Confidence Level')),
                        y=alt.Y('Role:N', sort='-x', axis=alt.Axis(title='')),
                        color=alt.Color('Confidence:Q', scale=alt.Scale(scheme='purples'), legend=None),
                        tooltip=['Role', alt.Tooltip('Confidence', format='.1%', title='Confidence')]
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, use_container_width=True)