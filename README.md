❤️ Heart Disease Prediction System
A machine learning web application that predicts heart disease risk from clinical patient features using a preprocessed ColumnTransformer pipeline and a tuned LogisticRegression classifier.   
main.ipynb
🚀 Live Demo: https://heart--disease--prediction--system.streamlit.app
📋 Project Overview
This project walks through exploratory data analysis, data cleaning, feature preprocessing, model benchmarking, hyperparameter tuning, evaluation, and interactive web deployment on Streamlit Community Cloud.   
main.ipynb
📊 Dataset: heart_disease_data.csv (303 initial records, 14 columns including binary target; 1 duplicate row dropped to leave 302 rows and 13 input features)
✂️ Train / Test Split: 80% training (241 samples) and 20% testing (61 samples), stratified on target with random_state=42
⚙️ Preprocessing (ColumnTransformer):
Numerical features (age, trestbps, chol, thalach, oldpeak): StandardScaler
Categorical features (cp, restecg, slope, ca, thal): OneHotEncoder(drop='first', handle_unknown='ignore')
Binary features (sex, fbs, exang): passthrough (expanding the 13 raw features to 22 processed features)
🤖 Models Compared: Logistic Regression, Decision Tree, Random Forest, Gradient Boost, AdaBoost, and XGBoost (tuned via RandomizedSearchCV)
🏆 Selected Final Model: Tuned LogisticRegression(solver='lbfgs', penalty='l2', max_iter=100, C=10, random_state=42)   
main.ipynb
📈 Model Performance
After hyperparameter tuning on X_train_processed (241 rows) and evaluation on X_test_processed (61 rows), Logistic Regression achieved the strongest balance of generalization, F1-score, and ROC-AUC.   
main.ipynb
Model	Train Accuracy	Test Accuracy	Test Recall	Test F1-Score	Test ROC-AUC
🏆 Logistic Regression	0.8838	0.8525	0.8788	0.8657	0.9015
Gradient Boost	1.0000	0.7541	0.8485	0.7887	0.8474
Random Forest	0.8880	0.7541	0.8182	0.7826	0.8582
Decision Tree	0.8257	0.7377	0.8788	0.7838	0.8295
XGBoost	0.8548	0.7049	0.9697	0.7805	0.8431
AdaBoost	0.8174	0.6885	0.8788	0.7532	0.7879
🩺 Input Features
Feature	Description
age	Age in years
sex	Sex (1 = Male, 0 = Female)
cp	Chest pain type (0–3)
trestbps	Resting blood pressure (mm Hg)
chol	Serum cholesterol (mg/dl)
fbs	Fasting blood sugar > 120 mg/dl (1 = True, 0 = False)
restecg	Resting electrocardiographic results (0–2)
thalach	Maximum heart rate achieved
exang	Exercise-induced angina (1 = Yes, 0 = No)
oldpeak	ST depression induced by exercise relative to rest
slope	Slope of the peak exercise ST segment (0–2)
ca	Number of major vessels (0–4) colored by fluoroscopy
thal	Thalassemia (0–3)
📁 Repository Structure
Plaintext
├── app.py                  # Streamlit web application
├── heart_disease_data.csv  # Heart disease dataset
├── main_6.ipynb            # EDA, preprocessing, tuning, and evaluation notebook
├── model.pkl               # Serialized trained Logistic Regression model
├── preprocessor.pkl        # Serialized fitted ColumnTransformer
└── requirements.txt        # Python dependencies
💻 Run Locally
Clone the repository and move into the project directory:
Bash
git clone <your-repository-url>
cd <your-repository-folder>
Install dependencies:
Bash
python3 -m pip install -r requirements.txt
Start the Streamlit app:
Bash
streamlit run app.py
⚠️ Disclaimer
This application is for educational and demonstration purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.
