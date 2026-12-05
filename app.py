from pathlib import Path
import pickle
import nltk
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="SpamShield AI", page_icon="🛡️", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_model.keras"
TOKENIZER_PATH = BASE_DIR / "models" / "tokenizer.pkl"


@st.cache_resource
def ensure_nltk_data() -> None:
    """Download required NLTK data safely at startup only if missing."""
    resources = (
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab/english", "punkt_tab"),
    )
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


ensure_nltk_data()
from preprocess import MAX_LEN, clean_text


@st.cache_resource
def load_files():
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


model, tokenizer = load_files()

st.title("🛡️ SpamShield AI")
st.write("AI-powered Spam Email Detection System")

email = st.text_area(
    "Enter your email content",
    placeholder="Paste your email here...",
    height=180
)

if st.button("Analyze Email", type="primary"):
    if not email.strip():
        st.warning("Please enter an email first.")
    else:
        cleaned = clean_text(email)
        sequence = tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(sequence, maxlen=MAX_LEN, padding="post", truncating="post")

        spam_prob = float(model.predict(padded, verbose=0)[0][0])

        st.progress(spam_prob)
        if spam_prob >= 0.5:
            st.error(f"🚨 Spam ({spam_prob:.1%} probability)")
        else:
            st.success(f"✅ Not Spam ({1 - spam_prob:.1%} probability)")
