import streamlit as st
import torch
import torch.nn as nn
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ==============================
# Load Vocabulary Dictionary
# ==============================
with open("tokenizer.pkl", "rb") as f:
    word2idx = pickle.load(f)

maxlen = 150

# ==============================
# Padding Function
# ==============================
def pad_sequence(sequence):
    if len(sequence) < maxlen:
        sequence = sequence + [0] * (maxlen - len(sequence))
    else:
        sequence = sequence[:maxlen]
    return sequence

# ==============================
# Define LSTM Model
# ==============================
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        hidden = self.dropout(hidden[-1])
        output = self.fc(hidden)
        return output

# IMPORTANT: Do NOT add +1
vocab_size = len(word2idx)

model = LSTMModel(vocab_size, 100, 128, 2)
model.load_state_dict(torch.load("fake_news_pytorch.pt", map_location="cpu"))
model.eval()

# ==============================
# NLTK Setup
# ==============================
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

# ==============================
# Text Preprocessing
# ==============================
def process_text(text):
    text = re.sub(r'\W', ' ', str(text))
    text = text.lower()

    words = word_tokenize(text)

    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]

    stop_words = set(stopwords.words("english"))
    words = [w for w in words if w not in stop_words and len(w) > 3]

    return words

# ==============================
# Prediction Function
# ==============================
def predict_news(text):
    words = process_text(text)

    # Convert words to indices
    seq = [word2idx.get(w, 0) for w in words]

    padded = pad_sequence(seq)

    tensor_input = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        output = model(tensor_input)
        prob = torch.softmax(output, dim=1)
        confidence, label = torch.max(prob, 1)

    return label.item(), confidence.item()

# ==============================
# Streamlit UI
# ==============================
st.title("📰 Fake News Detector")

news_input = st.text_area("Paste News Article Here")

if st.button("Check News"):
    if news_input.strip() == "":
        st.warning("Please enter text.")
    else:
        label, confidence = predict_news(news_input)

        if label == 0:
            st.error(f"⚠ Fake News (Confidence: {confidence*100:.2f}%)")
        else:
            st.success(f"✅ Real News (Confidence: {confidence*100:.2f}%)")
