import torch
import numpy as np
import pandas as pd
import json
import joblib  # to load the saved preprocessor
from model import CHDModel  # Ensure this matches the model used during training

# ====== Configuration ======
categorical_cols = ['sex', 'is_smoking']
numerical_cols = ['age', 'education', 'cigsPerDay', 'BPMeds', 'prevalentStroke',
                  'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI',
                  'heartRate', 'glucose']

# ====== Example Input (Modify or load dynamically) ======
user_input = {
    'age': 22,
    'education': 3,
    'sex': 'male',
    'is_smoking': 'Yes',
    'cigsPerDay': 4,
    'BPMeds': 0,
    'prevalentStroke': 0,
    'prevalentHyp': 0,
    'diabetes': 0,
    'totChol': 150,
    'sysBP': 120,
    'diaBP': 80,
    'BMI': 30,
    'heartRate': 78,
    'glucose': 120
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

# ====== Split Embedding into Tokens ======
for possible_tokens in range(2, embedding_dim + 1):
    if embedding_dim % possible_tokens == 0:
        embedding_tokens = possible_tokens
        token_dim = embedding_dim // embedding_tokens
        break

X_embed = np.array(embedding_vec).reshape(embedding_tokens, token_dim)
X_embed = np.expand_dims(X_embed, axis=0)  # shape (1, tokens, token_dim)

# ====== Load Model and Threshold ======
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Ensure this doesn't include any training-related code
model = CHDModel(X_struct.shape[1], token_dim, embedding_tokens).to(device)
model.load_state_dict(torch.load("best_chd_model_attn.pth", map_location=device))
model.eval()  # Set to evaluation mode to prevent training logic from running

with open("best_threshold.json", "r") as f:
    threshold = json.load(f)['threshold']

# ====== Predict ======
with torch.no_grad():  # Ensure no gradients are calculated during inference
    x_struct = torch.tensor(X_struct, dtype=torch.float32).to(device)
    x_embed = torch.tensor(X_embed, dtype=torch.float32).to(device)
    logit = model(x_struct, x_embed)
    prob = torch.sigmoid(logit).item()

# ====== Output ======
print(f"\nPredicted probability of CHD: {prob:.4f}")
print(f"Based on threshold {threshold:.2f}, CHD prediction: {'YES' if prob > threshold else 'NO'}")
