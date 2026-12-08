import pandas as pd
import pickle
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("Heart Disease Prediction")
st.write("Enter patient details to predict heart disease risk.")


@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        prep = pickle.load(f)
    with open("model.pkl", "rb") as f:
        mdl = pickle.load(f)
    return prep, mdl


preprocessor, model = load_artifacts()

age = st.number_input("Age", min_value=1, max_value=120, value=55)
sex = st.selectbox("Sex (1 = Male, 0 = Female)", options=[1, 0], index=0)
cp = st.selectbox("Chest Pain Type (cp: 0–3)", options=[0, 1, 2, 3], index=0)
trestbps = st.number_input("Resting Blood Pressure (trestbps)", min_value=50, max_value=260, value=130)
chol = st.number_input("Cholesterol (chol)", min_value=80, max_value=650, value=240)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[0, 1], index=0)
restecg = st.selectbox("Resting ECG (restecg: 0–2)", options=[0, 1, 2], index=1)
thalach = st.number_input("Max Heart Rate (thalach)", min_value=50, max_value=250, value=150)
exang = st.selectbox("Exercise Induced Angina (exang)", options=[0, 1], index=0)
oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
slope = st.selectbox("Slope (slope: 0–2)", options=[0, 1, 2], index=1)
ca = st.selectbox("Major Vessels Colored (ca: 0–4)", options=[0, 1, 2, 3, 4], index=0)
thal = st.selectbox("Thalassemia (thal: 0–3)", options=[0, 1, 2, 3], index=2)

if st.button("Predict"):
    input_df = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }
        ]
    )

    X_input_processed = preprocessor.transform(input_df)
    pred = model.predict(X_input_processed)[0]
    prob = model.predict_proba(X_input_processed)[0][1]

    if pred == 1:
        st.error(f"Heart Disease Likely (Probability: {prob:.2%})")
    else:
        st.success(f"No Heart Disease Likely (Probability: {prob:.2%})")