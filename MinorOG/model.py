import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import matplotlib.pyplot as plt
import json

# ====== Load Structured Data ======
df = pd.read_csv('train.csv')
df = df.dropna(subset=['TenYearCHD'])

# ====== Preprocessing ======
categorical_cols = ['sex', 'is_smoking']
numerical_cols = ['age', 'education', 'cigsPerDay', 'BPMeds', 'prevalentStroke',
                  'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI',
                  'heartRate', 'glucose']
label_col = 'TenYearCHD'

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ]), numerical_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
    ]), categorical_cols)
])

X_struct = preprocessor.fit_transform(df[numerical_cols + categorical_cols])
import joblib

# After preprocessor.fit(...)
joblib.dump(preprocessor, 'preprocessor.pkl')

y = df[label_col].values

# ====== Load RDF2Vec Embeddings ======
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

# ====== Generate Tokens from Embeddings ======
for possible_tokens in range(2, embedding_dim + 1):
    if embedding_dim % possible_tokens == 0:
        embedding_tokens = possible_tokens
        token_dim = embedding_dim // embedding_tokens
        break

X_embed = np.tile(embedding_vec, (len(df), 1)).reshape(len(df), embedding_tokens, token_dim)

# ====== Dataset ======
class CHDDataset(Dataset):
    def __init__(self, X_struct, X_embed, y):
        self.X_struct = torch.tensor(X_struct, dtype=torch.float32)
        self.X_embed = torch.tensor(X_embed, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_struct[idx], self.X_embed[idx], self.y[idx]

# ====== Attention Block ======
class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        return self.norm(x + self.ff(x))

# ====== CHD Model ======
class CHDModel(nn.Module):
    def __init__(self, struct_dim, token_dim, num_tokens):
        super().__init__()
        self.struct_net = nn.Sequential(
            nn.Linear(struct_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
        )

        self.embed_attn = nn.Sequential(
            AttentionBlock(token_dim, heads=2),
            nn.Flatten(),
            nn.Linear(num_tokens * token_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.combined = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_struct, x_embed_seq):
        s = self.struct_net(x_struct)
        e = self.embed_attn(x_embed_seq)
        x = torch.cat([s, e], dim=1)
        return self.combined(x).squeeze()

# ====== Utility: Threshold Tuner ======
def find_best_threshold(y_true, probs, thresholds=np.arange(0.1, 0.9, 0.01)):
    best_thresh, best_f1 = 0.5, 0
    for t in thresholds:
        preds = (probs > t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return best_thresh, best_f1

# ====== Prepare Data ======
X_train_s, X_test_s, X_train_e, X_test_e, y_train, y_test = train_test_split(
    X_struct, X_embed, y, test_size=0.2, random_state=42, stratify=y
)

train_ds = CHDDataset(X_train_s, X_train_e, y_train)
test_ds = CHDDataset(X_test_s, X_test_e, y_test)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
test_dl = DataLoader(test_ds, batch_size=64)

# ====== Training Setup ======
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CHDModel(X_struct.shape[1], token_dim, embedding_tokens).to(device)

# Handle class imbalance
pos_weight = torch.tensor([(len(y_train) - sum(y_train)) / sum(y_train)], dtype=torch.float32).to(device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

train_losses, val_losses = [], []
accuracies, precisions, recalls, f1s = [], [], [], []

best_loss = float('inf')
best_thresh = 0.5
patience = 10
counter = 0
num_epochs = 100

# ====== Training Loop ======
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for xb_s, xb_e, yb in train_dl:
        xb_s, xb_e, yb = xb_s.to(device), xb_e.to(device), yb.to(device)
        logits = model(xb_s, xb_e)
        loss = loss_fn(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_losses.append(total_loss / len(train_dl))

    # Validation
    model.eval()
    val_loss, all_logits, all_labels = 0, [], []
    with torch.no_grad():
        for xb_s, xb_e, yb in test_dl:
            xb_s, xb_e, yb = xb_s.to(device), xb_e.to(device), yb.to(device)
            logits = model(xb_s, xb_e)
            val_loss += loss_fn(logits, yb).item()
            all_logits.extend(logits.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
    val_loss /= len(test_dl)
    val_losses.append(val_loss)

    # Find best threshold
    probs = torch.sigmoid(torch.tensor(all_logits)).numpy()
    threshold, best_f1 = find_best_threshold(all_labels, probs)
    best_thresh = threshold

    preds = (probs > threshold).astype(int)
    acc = accuracy_score(all_labels, preds)
    prec = precision_score(all_labels, preds, zero_division=0)
    rec = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)

    accuracies.append(acc)
    precisions.append(prec)
    recalls.append(rec)
    f1s.append(f1)

    print(f"Epoch {epoch+1}: Train Loss = {train_losses[-1]:.4f}, "
          f"Val Loss = {val_loss:.4f}, Threshold = {threshold:.2f}, "
          f"Accuracy = {acc:.4f}, Precision = {prec:.4f}, Recall = {rec:.4f}, F1 = {f1:.4f}")

    if val_loss < best_loss:
        best_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), "best_chd_model_attn.pth")
        with open("best_threshold.json", "w") as f:
            json.dump({"threshold": float(best_thresh)}, f)
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping triggered.")
            break

# ====== Plotting ======
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss Curve')

plt.subplot(1, 2, 2)
plt.plot(accuracies, label='Accuracy')
plt.plot(precisions, label='Precision')
plt.plot(recalls, label='Recall')
plt.plot(f1s, label='F1 Score')
plt.xlabel('Epoch')
plt.ylabel('Metric Score')
plt.legend()
plt.title('Evaluation Metrics')

plt.tight_layout()
plt.savefig('training_metrics_with_attention.png')
plt.close()