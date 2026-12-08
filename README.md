# ❤️ Heart Disease Prediction System

A machine learning web application that predicts heart disease risk from clinical patient features using a preprocessed `ColumnTransformer` pipeline and a tuned `LogisticRegression` classifier.

🚀 **Live Demo:** https://heart--disease--prediction--system.streamlit.app

---

## 📋 Project Overview

This project covers exploratory data analysis, data cleaning, feature preprocessing, model benchmarking, hyperparameter tuning, evaluation, and web deployment on Streamlit Community Cloud.

* 📊 **Dataset:** `heart_disease_data.csv` — 303 initial records and 14 columns (1 duplicate row dropped, leaving 302 rows and 13 input features)
* ✂️ **Train / Test Split:** 80% training (`241` samples) and 20% testing (`61` samples), stratified on `target` with `random_state=42`
* ⚙️ **Numerical Features (`StandardScaler`):** `age`, `trestbps`, `chol`, `thalach`, `oldpeak`
* ⚙️ **Categorical Features (`OneHotEncoder(drop='first', handle_unknown='ignore')`):** `cp`, `restecg`, `slope`, `ca`, `thal`
* ⚙️ **Binary Features (`passthrough`):** `sex`, `fbs`, `exang` (13 raw features expanded to 22 processed features)
* 🤖 **Models Compared:** Logistic Regression, Decision Tree, Random Forest, Gradient Boost, AdaBoost, and XGBoost (tuned via `RandomizedSearchCV`)
* 🏆 **Selected Final Model:** Tuned `LogisticRegression(solver='lbfgs', penalty='l2', max_iter=100, C=10, random_state=42)`[cite: 6]

---

## 📈 Model Performance

After tuning on `X_train_processed` (`241` rows) and evaluating on `X_test_processed` (`61` rows), **Logistic Regression** delivered the strongest overall test accuracy, F1-score, and ROC-AUC.

* 🏆 **Logistic Regression** — Train Acc: `0.8838` | Test Acc: `0.8525` | Test Recall: `0.8788` | Test F1: `0.8657` | Test ROC-AUC: `0.9015`
* 🌲 **Gradient Boost** — Train Acc: `1.0000` | Test Acc: `0.7541` | Test Recall: `0.8485` | Test F1: `0.7887` | Test ROC-AUC: `0.8474`
* 🌳 **Random Forest** — Train Acc: `0.8880` | Test Acc: `0.7541` | Test Recall: `0.8182` | Test F1: `0.7826` | Test ROC-AUC: `0.8582`
* 🌿 **Decision Tree** — Train Acc: `0.8257` | Test Acc: `0.7377` | Test Recall: `0.8788` | Test F1: `0.7838` | Test ROC-AUC: `0.8295`
* ⚡ **XGBoost** — Train Acc: `0.8548` | Test Acc: `0.7049` | Test Recall: `0.9697` | Test F1: `0.7805` | Test ROC-AUC: `0.8431`
* 🚀 **AdaBoost** — Train Acc: `0.8174` | Test Acc: `0.6885` | Test Recall: `0.8788` | Test F1: `0.7532` | Test ROC-AUC: `0.7879`[cite: 6]

---

## 🩺 Input Features

* `age` — Age in years
* `sex` — Sex (`1` = Male, `0` = Female)
* `cp` — Chest pain type (`0`–`3`)
* `trestbps` — Resting blood pressure (mm Hg)
* `chol` — Serum cholesterol (mg/dl)
* `fbs` — Fasting blood sugar > 120 mg/dl (`1` = True, `0` = False)
* `restecg` — Resting electrocardiographic results (`0`–`2`)
* `thalach` — Maximum heart rate achieved
* `exang` — Exercise-induced angina (`1` = Yes, `0` = No)
* `oldpeak` — ST depression induced by exercise relative to rest
* `slope` — Slope of the peak exercise ST segment (`0`–`2`)
* `ca` — Number of major vessels (`0`–`4`) colored by fluoroscopy
* `thal` — Thalassemia (`0`–`3`)[cite: 6]

---

## 📁 Repository Structure

* `app.py` — Streamlit web application
* `heart_disease_data.csv` — Heart disease dataset
* `main_6.ipynb` — EDA, preprocessing, tuning, and evaluation notebook
* `model.pkl` — Serialized trained Logistic Regression model
* `preprocessor.pkl` — Serialized fitted ColumnTransformer
* `requirements.txt` — Python dependencies[cite: 6]

---

## 💻 Run Locally

* `git clone <your-repository-url>` — Clone the repository
* `cd <your-repository-folder>` — Enter the project folder
* `python3 -m pip install -r requirements.txt` — Install required packages
* `streamlit run app.py` — Launch the Streamlit app

---

## ⚠️ Disclaimer

This application is for educational and demonstration purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.
