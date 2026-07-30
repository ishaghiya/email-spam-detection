import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detector AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Custom CSS for rich aesthetics
st.markdown("""
    <style>
    /* Global styling */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Header card */
    .header-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.3);
    }
    
    .title-text {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    
    /* Result Badges */
    .spam-badge {
        background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 800;
        padding: 1.2rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(220, 38, 38, 0.4);
        margin: 1rem 0;
    }
    
    .ham-badge {
        background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 800;
        padding: 1.2rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(22, 163, 74, 0.4);
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load saved vectorizer and model
@st.cache_resource
def load_model():
    with open('vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    return tfidf, model

tfidf, model = load_model()

# Preprocessing function
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [i for i in tokens if i.isalnum()]
    tokens = [i for i in tokens if i not in stop_words and i not in string.punctuation]
    tokens = [ps.stem(i) for i in tokens]
    return " ".join(tokens)

# Main Header
st.markdown("""
<div class="header-card">
    <div class="title-text">📱 AI SMS Spam Classifier</div>
    <p style="color: #94a3b8; font-size: 1.15rem; margin-bottom: 0;">
        Detect whether an incoming text message is <strong>Legitimate (Ham)</strong> or <strong>Spam/Phishing</strong> in real time using Machine Learning.
    </p>
</div>
""", unsafe_allow_html=True)

# Quick Stats Banner
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Precision</h4><h2 style="color:#a855f7;margin:0;">99.25%</h2></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Accuracy</h4><h2 style="color:#3b82f6;margin:0;">97.58%</h2></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Spam Corpus</h4><h2 style="color:#ec4899;margin:0;">9,941 Words</h2></div>', unsafe_allow_html=True)
with col4:
    st.markdown('<div class="metric-card"><h4 style="color:#94a3b8;margin:0;">Vocabulary</h4><h2 style="color:#10b981;margin:0;">3,000 Features</h2></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Quick Test Buttons
st.markdown("##### 💡 Try Sample SMS Messages:")
sample_cols = st.columns(4)

if 'input_text' not in st.session_state:
    st.session_state['input_text'] = ""

if sample_cols[0].button("🎁 Prize Spam"):
    st.session_state['input_text'] = "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Call 09061701461 now to claim!"

if sample_cols[1].button("☕ Coffee Meeting"):
    st.session_state['input_text'] = "Hey mate, are we still meeting for coffee today at 4 PM near downtown?"

if sample_cols[2].button("🚨 Urgent Bank Alert"):
    st.session_state['input_text'] = "URGENT! Your bank account has been compromised. Call 08712460324 immediately to verify your security details!"

if sample_cols[3].button("📝 Work Note"):
    st.session_state['input_text'] = "Could you please forward the slide deck and meeting notes when you get a chance?"

# Input Text Area
input_sms = st.text_area(
    "Enter SMS Message to Analyze:",
    value=st.session_state['input_text'],
    height=140,
    placeholder="Type or paste any SMS message here..."
)

# Analyze Button
if st.button("🚀 Analyze Message", type="primary", use_container_width=True):
    if not input_sms.strip():
        st.warning("⚠️ Please enter a valid message before analyzing.")
    else:
        # Preprocess input message
        transformed = transform_text(input_sms)
        vector_input = tfidf.transform([transformed]).toarray()
        
        # Predict
        prediction = model.predict(vector_input)[0]
        probabilities = model.predict_proba(vector_input)[0]
        
        spam_prob = probabilities[1] * 100
        ham_prob = probabilities[0] * 100
        
        st.markdown("### 📊 Classification Output")
        
        if prediction == 1:
            st.markdown(f'<div class="spam-badge">🚨 SPAM DETECTED ({spam_prob:.2f}% Confidence)</div>', unsafe_allow_html=True)
            st.error("⚠️ **Warning:** This message shows characteristics of spam or promotional fraud.")
        else:
            st.markdown(f'<div class="ham-badge">✅ LEGITIMATE (HAM) ({ham_prob:.2f}% Confidence)</div>', unsafe_allow_html=True)
            st.success("✅ **Safe:** This message appears to be genuine communication.")
            
        # Probability Breakdown
        st.markdown("#### Confidence Breakdown")
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.write(f"**Legitimate (Ham):** `{ham_prob:.2f}%`")
            st.progress(float(probabilities[0]))
        with res_col2:
            st.write(f"**Spam Probability:** `{spam_prob:.2f}%`")
            st.progress(float(probabilities[1]))

        # Transformed Text Details
        with st.expander("🛠️ View Internal Preprocessing Steps"):
            st.write("**Original Text:**", input_sms)
            st.write("**Cleaned & Stemmed Tokens:**", transformed)
