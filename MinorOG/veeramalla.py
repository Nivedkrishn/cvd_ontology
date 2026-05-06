import torch
import numpy as np
import pandas as pd
import json
import joblib
import streamlit as st
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from model import CHDModel

# ====== Page Config & Custom CSS ======
st.set_page_config(page_title="Heart Disease Risk Predictor", layout="wide")
st.markdown("""
    <style>
        html, body, [class*="css"] {
            font-family: 'Segoe UI', sans-serif;
            background-color: #f4f6f9;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        h1, h2, h3, h4 {
            color: #1f2e45;
        }
        .stButton > button {
            background-color: #e63946;
            color: white;
            font-weight: bold;
            border: none;
            border-radius: 8px;
            padding: 10px 20px;
        }
        .stButton > button:hover {
            background-color: #d62828;
            color: white;
        }
        .stMetric label {
            font-size: 1.25rem;
            color: #264653;
        }
        .metric-value {
            font-size: 2rem;
            color: #1d3557;
        }
        .feature-box {
            
            border-radius: 1rem;
            padding: 1rem 1.5rem;
            box-shadow: 0 2px 6px rgba(0,0,0,0.05);
            margin-bottom: 1rem;
        }
    </style>
""", unsafe_allow_html=True)

# ====== Title & Intro ======
st.title("🫀 Heart Disease Risk Predictor")


# ====== Feature Configs ======
categorical_cols = ['sex', 'is_smoking']
numerical_cols = [
    'age', 'education', 'cigsPerDay', 'BPMeds', 'prevalentStroke',
    'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI',
    'heartRate', 'glucose'
]

feature_display_names = {
    'age': 'Age',
    'education': 'Education Level',
    'cigsPerDay': 'Cigarettes Per Day',
    'BPMeds': 'BP Medication',
    'prevalentStroke': 'History of Stroke',
    'prevalentHyp': 'Hypertension',
    'diabetes': 'Diabetes',
    'totChol': 'Total Cholesterol (mg/dL)',
    'sysBP': 'Systolic Blood Pressure (mmHg)',
    'diaBP': 'Diastolic Blood Pressure (mmHg)',
    'BMI': 'Body Mass Index (BMI)',
    'heartRate': 'Heart Rate (bpm)',
    'glucose': 'Glucose Level (mg/dL)',
    'sex_female': 'Sex: Female',
    'sex_male': 'Sex: Male',
    'is_smoking_No': 'Non-Smoker',
    'is_smoking_Yes': 'Smoker'
}

# ====== User Input Form ======
st.subheader("📝 Provide Your Health Details")
st.markdown("Fill in your information to assess your CHD risk:")

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider('Age', 20, 100, 50)
        education = st.selectbox('Education Level (1=Primary to 4=Higher)', [1, 2, 3, 4])
        sex = st.radio('Sex', ['male', 'female'], horizontal=True)
        is_smoking = st.radio('Currently Smoking?', ['Yes', 'No'], horizontal=True)
        cigsPerDay = st.slider('Cigarettes Per Day', 0, 60, 0)
        BPMeds = st.radio('On Blood Pressure Medication?', [0, 1], horizontal=True)
        prevalentStroke = st.radio('History of Stroke?', [0, 1], horizontal=True)

    with col2:
        prevalentHyp = st.radio('Hypertension Present?', [0, 1], horizontal=True)
        diabetes = st.radio('Diabetes?', [0, 1], horizontal=True)
        totChol = st.slider('Total Cholesterol (mg/dL)', 100, 400, 200)
        sysBP = st.slider('Systolic BP (mmHg)', 80, 250, 120)
        diaBP = st.slider('Diastolic BP (mmHg)', 50, 150, 80)
        BMI = st.slider('Body Mass Index', 10.0, 60.0, 25.0)
        heartRate = st.slider('Heart Rate (bpm)', 40, 200, 75)
        glucose = st.slider('Glucose Level (mg/dL)', 50, 300, 100)

    submitted = st.form_submit_button("🔍 Predict CHD Risk")

# ====== Prediction Logic ======
if submitted:
    user_input = {
        'age': age, 'education': education, 'sex': sex, 'is_smoking': is_smoking,
        'cigsPerDay': cigsPerDay, 'BPMeds': BPMeds, 'prevalentStroke': prevalentStroke,
        'prevalentHyp': prevalentHyp, 'diabetes': diabetes, 'totChol': totChol,
        'sysBP': sysBP, 'diaBP': diaBP, 'BMI': BMI, 'heartRate': heartRate, 'glucose': glucose
    }

    preprocessor = joblib.load('preprocessor.pkl')
    df_input = pd.DataFrame([user_input])
    X_struct = preprocessor.transform(df_input[numerical_cols + categorical_cols])
    input_feature_names = preprocessor.get_feature_names_out(numerical_cols + categorical_cols)
    input_feature_display_names = [feature_display_names.get(f, f) for f in input_feature_names]

    @st.cache_data(show_spinner=False)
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

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CHDModel(X_struct.shape[1], token_dim, embedding_tokens).to(device)
    model.load_state_dict(torch.load("best_chd_model_attn.pth", map_location=device))
    model.eval()

    with open("best_threshold.json", "r") as f:
        threshold = json.load(f)['threshold']

    @st.cache_data(show_spinner=False)
    def get_background_data():
        df_background = pd.read_csv("train.csv")
        df_background = df_background[numerical_cols + categorical_cols]
        return np.array(preprocessor.transform(df_background[:100]), dtype=np.float32)

    background_np = get_background_data()

    with st.spinner("Making prediction and interpreting results..."):
        with torch.no_grad():
            x_struct = torch.tensor(X_struct, dtype=torch.float32).to(device)
            x_embed = torch.tensor(X_embed, dtype=torch.float32).to(device)
            logit = model(x_struct, x_embed)
            prob = torch.sigmoid(logit).item()

        prediction = "YES" if prob > threshold else "NO"
        color = "#e63946" if prediction == "YES" else "#2a9d8f"

        st.markdown("---")
        st.metric(label="**Predicted CHD Probability**", value=f"{100*prob:.4f} %")
        st.markdown(f"### CHD Prediction: <span style='color:{color}; font-weight:bold'>{prediction}</span> (Threshold = {threshold:.2f})", unsafe_allow_html=True)

        def predict_fn(x):
            x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
            x_embed_tensor = torch.tensor(X_embed).repeat(x.shape[0], 1, 1).to(device)
            with torch.no_grad():
                logit = model(x_tensor, x_embed_tensor)
                prob = torch.sigmoid(logit).cpu().numpy()
            return prob.reshape(-1, 1)

        explainer = shap.Explainer(predict_fn, background_np, feature_names=input_feature_display_names)
        shap_values = explainer(np.array(X_struct, dtype=np.float32))

        st.subheader("🔍 Top Features Contributing to Your Risk")
        fig, ax = plt.subplots()
        shap.plots.bar(shap_values[0], max_display=10, show=False, ax=ax)
        st.pyplot(fig)

        st.markdown("#### 💡 How to Interpret This Chart")
        st.markdown("""
        - **Positive bars** → risk-increasing factors.
        - **Negative bars** → risk-reducing or neutral factors.
        - Top features help explain your prediction.
        """)

        st.subheader("📌 Personalized Health Advice")

        def generate_feature_advice(feature, shap_val):
            if "Blood Pressure" in feature:
                return "🧺 Manage blood pressure with diet, exercise, and medication." if shap_val > 0 else "✅ Blood pressure is well-managed."
            elif "BMI" in feature:
                return "🏃 Work on weight control with diet and activity." if shap_val > 0 else "✅ BMI is in a healthy range."
            elif "Cigarettes" in feature or "Smoker" in feature:
                return "🚭 Quit smoking to drastically reduce heart risk." if shap_val > 0 else "✅ Not smoking reduces your CHD risk."
            elif "Cholesterol" in feature:
                return "🥗 Adopt a cholesterol-lowering diet." if shap_val > 0 else "✅ Cholesterol is in a healthy range."
            elif "Diabetes" in feature:
                return "🧦 Monitor and control blood sugar." if shap_val > 0 else "✅ No diabetes risk factor noted."
            elif "Glucose" in feature:
                return "🍬 Watch sugar intake if glucose is high." if shap_val > 0 else "✅ Glucose level is normal."
            elif "Heart Rate" in feature:
                return "❤️ Irregular heart rate may need further checks." if shap_val > 0 else "✅ Heart rate is within normal limits."
            elif "Age" in feature:
                return "⏳ Aging increases risk; focus on modifiable factors." if shap_val > 0 else "✅ Age isn’t currently raising risk."
            elif "Hypertension" in feature:
                return "🔴 Control high BP to reduce risk." if shap_val > 0 else "✅ No hypertension noted."
            elif "Stroke" in feature:
                return "🧠 Past strokes raise risk—monitor closely." if shap_val > 0 else "✅ No prior stroke."
            elif "BP Medication" in feature:
                return "💊 Continue meds as prescribed and monitor BP." if shap_val > 0 else "✅ No need for BP meds suggests good control."
            elif "Education" in feature:
                return "🎓 Education influences health literacy." if shap_val < 0 else "ℹ️ Education may slightly impact outcomes."
            elif "Sex" in feature:
                return "👤 Males can be at higher CHD risk." if "Male" in feature and shap_val > 0 else "✅ Sex is not elevating risk."
            else:
                return "🧠 Maintain healthy habits and checkups."

        top_features = sorted(zip(input_feature_display_names, shap_values[0].values), key=lambda x: abs(x[1]), reverse=True)[:5]
        for feat_name, val in top_features:
            advice = generate_feature_advice(feat_name, val)
            st.markdown(f"<div class='feature-box'><b>{feat_name}</b>: {advice}</div>", unsafe_allow_html=True)
