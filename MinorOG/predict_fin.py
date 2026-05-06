import torch
import numpy as np
import pandas as pd
import json
import joblib
import streamlit as st
from model import CHDModel

# ====== Configuration ======
categorical_cols = ['sex', 'is_smoking']
numerical_cols = ['age', 'education', 'cigsPerDay', 'BPMeds', 'prevalentStroke',
                  'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI',
                  'heartRate', 'glucose']

st.title("Heart Disease Risk Predictor")

# ====== Streamlit Inputs ======
user_input = {
    'age': st.slider('Age', 20, 100, 50),
    'education': st.selectbox('Education Level (1=Primary, 2=Secondary, 3=College, 4=Graduate)', [1, 2, 3, 4]),
    'sex': st.selectbox('Sex', ['male', 'female']),
    'is_smoking': st.selectbox('Currently Smoking?', ['Yes', 'No']),
    'cigsPerDay': st.number_input('Cigarettes Per Day', min_value=0, max_value=60, value=0),
    'BPMeds': st.selectbox('On BP Medication?', [0, 1]),
    'prevalentStroke': st.selectbox('History of Stroke?', [0, 1]),
    'prevalentHyp': st.selectbox('Hypertension Present?', [0, 1]),
    'diabetes': st.selectbox('Diabetes?', [0, 1]),
    'totChol': st.number_input('Total Cholesterol', min_value=100, max_value=400, value=200),
    'sysBP': st.number_input('Systolic BP', min_value=80, max_value=250, value=120),
    'diaBP': st.number_input('Diastolic BP', min_value=50, max_value=150, value=80),
    'BMI': st.number_input('BMI', min_value=10.0, max_value=60.0, value=25.0),
    'heartRate': st.number_input('Heart Rate', min_value=40, max_value=200, value=75),
    'glucose': st.number_input('Glucose', min_value=50, max_value=300, value=100)
}

# ====== Load Preprocessor ======
preprocessor = joblib.load('preprocessor.pkl')

# ====== Preprocess Input ======
df_input = pd.DataFrame([user_input])
X_struct = preprocessor.transform(df_input[numerical_cols + categorical_cols])

# ====== Load RDF2Vec Embedding ======
def load_embeddings(file_path):
    embeddings = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) <= 2:
                continue
            try:
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                embeddings.append(vec)
            except ValueError:
                continue
    return embeddings[0] if embeddings else np.zeros(100)

embedding_vec = load_embeddings('cvd_rdf2vec_enhanced.txt')
embedding_dim = len(embedding_vec)

for possible_tokens in range(2, embedding_dim + 1):
    if embedding_dim % possible_tokens == 0:
        embedding_tokens = possible_tokens
        token_dim = embedding_dim // embedding_tokens
        break

X_embed = np.array(embedding_vec).reshape(embedding_tokens, token_dim)
X_embed = np.expand_dims(X_embed, axis=0)

# ====== Load Model and Threshold ======
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CHDModel(X_struct.shape[1], token_dim, embedding_tokens).to(device)
model.load_state_dict(torch.load("best_chd_model_attn.pth", map_location=device))
model.eval()

with open("best_threshold.json", "r") as f:
    threshold = json.load(f)['threshold']

# ====== Predict and Display ======
if st.button("Predict CHD Risk"):
    with torch.no_grad():
        x_struct = torch.tensor(X_struct, dtype=torch.float32).to(device)
        x_embed = torch.tensor(X_embed, dtype=torch.float32).to(device)
        logit = model(x_struct, x_embed)
        prob = torch.sigmoid(logit).item()

    st.subheader(f"Predicted CHD Probability: {prob:.4f}")
    prediction = "YES" if prob > threshold else "NO"
    st.markdown(f"### CHD Prediction: **{prediction}** (Threshold = {threshold:.2f})")
