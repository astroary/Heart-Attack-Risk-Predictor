import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.metrics import f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Load models
def load_model(filename):
    with open(filename, 'rb') as file:
        return pickle.load(file)

gradient_boosting_model = load_model("gradient_boosting_model.pkl")
logistic_regression_model = load_model("logistic_regression_model.pkl")
knn_model = load_model("knn_model.pkl")
svm_model = joblib.load("svm_model.joblib") # joblib works with svm but pickle has issues for whatever reason

# Load scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load test data
with open('X_test.pkl', 'rb') as f:
    X_test = pickle.load(f)
with open('y_test.pkl', 'rb') as f:
    y_test = pickle.load(f)

# Majority voting function
def majority_vote(*predictions):
    prediction_matrix = np.column_stack(predictions)
    return np.apply_along_axis(lambda x: np.argmax(np.bincount(x)), axis=1, arr=prediction_matrix)

# Function to make predictions (KNN has been a special case, cause there's only 5 features)
def predict(model, X, is_knn=False):
    if is_knn:
        # KNN only uses 5 functions
        X_knn = X[:, :5]
        return model.predict(X_knn)
    return model.predict(X)

# Function to evaluate each model
def evaluate_model(y_true, y_pred):
    f1 = f1_score(y_true, y_pred)
    return f1

# Function to create gauge chart to display risk of heart attack for each model
def create_gauge_chart(prediction_prob):
    fig, ax = plt.subplots(figsize=(3, 3), subplot_kw=dict(projection='polar'))
    theta = np.linspace(0, 1.5*np.pi, 100)
    r = 1
    ax.plot(theta, [r]*100, color='lightgrey', lw=15)
    ax.plot(theta[:int(100*prediction_prob)], [r]*int(100*prediction_prob), color='red', lw=15)
    ax.set_yticks([])
    ax.set_xticks([0, np.pi/2, np.pi, 1.5*np.pi])
    ax.set_xticklabels(['0%', '33%', '67%', '100%'])
    ax.spines['polar'].set_visible(False)
    ax.set_title('Risk Level', fontweight='bold')
    return fig

# Markup starts here
st.title('Heart Attack Risk Prediction Dashboard')

st.write("""
This dashboard uses multiple machine learning models to predict the likelihood of a heart attack based on various health metrics.
You can view predictions from individual models as well as an ensemble model, along with their performance metrics.
""")

# Sidebar for user input
st.sidebar.header('User Input Features')


# Create input fields for each feature
age = st.sidebar.slider('Age', 20, 80, 50)
sex = st.sidebar.selectbox('Sex', ['Male', 'Female'])
cp = st.sidebar.selectbox('Chest Pain Type', ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'])
trtbps = st.sidebar.slider('Resting Blood Pressure (mm Hg)', 90, 200, 120)
chol = st.sidebar.slider('Cholesterol (mg/dl)', 100, 600, 200)
fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', ['No', 'Yes'])
restecg = st.sidebar.selectbox('Resting ECG Results', ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'])
thalachh = st.sidebar.slider('Maximum Heart Rate Achieved', 70, 220, 150)
exng = st.sidebar.selectbox('Exercise Induced Angina', ['No', 'Yes'])
oldpeak = st.sidebar.slider('ST Depression', 0.0, 6.2, 1.0)
slp = st.sidebar.selectbox('Slope of Peak Exercise ST Segment', ['Upsloping', 'Flat', 'Downsloping'])
caa = st.sidebar.slider('Number of Major Vessels (0-3)', 0, 3, 0)
thall = st.sidebar.selectbox('Thalassemia', ['Normal', 'Fixed Defect', 'Reversible Defect'])

# Convert categorical inputs to numerical
sex = 1 if sex == 'Male' else 0
cp = ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'].index(cp) + 1
fbs = 1 if fbs == 'Yes' else 0
restecg = ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'].index(restecg)
exng = 1 if exng == 'Yes' else 0
slp = ['Upsloping', 'Flat', 'Downsloping'].index(slp)
thall = ['Normal', 'Fixed Defect', 'Reversible Defect'].index(thall) + 1

# Create a DataFrame with user input
user_input = pd.DataFrame({
    'age': [age], 'sex': [sex], 'cp': [cp], 'trtbps': [trtbps],
    'chol': [chol], 'fbs': [fbs], 'restecg': [restecg], 'thalachh': [thalachh],
    'exng': [exng], 'oldpeak': [oldpeak], 'slp': [slp], 'caa': [caa], 'thall': [thall]
})

# Scale the input
user_input_scaled = scaler.transform(user_input)

# Make predictions
gbm_pred = predict(gradient_boosting_model, user_input_scaled)
lr_pred = predict(logistic_regression_model, user_input_scaled)
knn_pred = predict(knn_model, user_input_scaled, is_knn=True)
svm_pred = predict(svm_model, user_input_scaled)

# Ensemble prediction
ensemble_pred = majority_vote(gbm_pred, lr_pred, knn_pred, svm_pred)

# Display predictions with gauge charts
st.header('Model Predictions')
col1, col2, col3, col4, col5 = st.columns(5)

models = {
    "Gradient Boosting": (gradient_boosting_model, gbm_pred),
    "Logistic Regression": (logistic_regression_model, lr_pred),
    "KNN": (knn_model, knn_pred),
    "SVM": (svm_model, svm_pred),
    "Ensemble": (None, ensemble_pred)
}

for (col, (name, (model, pred))) in zip([col1, col2, col3, col4, col5], models.items()):
    with col:
        st.subheader(name)
        if model is not None and hasattr(model, 'predict_proba'):
            prob = model.predict_proba(user_input_scaled if name != "KNN" else user_input_scaled[:, :5])[:, 1][0]
        else:
            prob = pred[0]
        fig = create_gauge_chart(prob)
        st.pyplot(fig)
        st.write(f"{'Higher' if pred[0] == 1 else 'Lower'} chance of heart attack")

# Model Performance
st.header('Model Performance on Test Data')

# Evaluate models on test data
X_test_scaled = scaler.transform(X_test)
test_predictions = {
    "Gradient Boosting": predict(gradient_boosting_model, X_test_scaled),
    "Logistic Regression": predict(logistic_regression_model, X_test_scaled),
    "K-Nearest Neighbors": predict(knn_model, X_test_scaled, is_knn=True),
    "Support Vector Machine": predict(svm_model, X_test_scaled),
    "Ensemble Model": majority_vote(
        predict(gradient_boosting_model, X_test_scaled),
        predict(logistic_regression_model, X_test_scaled),
        predict(knn_model, X_test_scaled, is_knn=True),
        predict(svm_model, X_test_scaled)
    )
}

# Create a bar chart for F1 scores
f1_scores = {name: f1_score(y_test, pred) for name, pred in test_predictions.items()}
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(f1_scores.keys(), f1_scores.values())
ax.set_ylabel('F1 Score')
ax.set_title('Model Performance Comparison')
ax.set_ylim(0, 1)
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}',
            ha='center', va='bottom')
plt.xticks(rotation=45, ha='right')
st.pyplot(fig)

# Display confusion matrices
st.subheader('Confusion Matrices')
col1, col2 = st.columns(2)
for i, (name, pred) in enumerate(test_predictions.items()):
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'{name} Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    (col1 if i % 2 == 0 else col2).pyplot(fig)

st.write("""
## How to Use This Dashboard

1. Use the sidebar on the left to input patient health metrics:
   - Age: Patient's age
   - Sex: Patient's sex (Male/Female)
   - Chest Pain Type: Type of chest pain experienced
   - Resting Blood Pressure: Blood pressure (in mm Hg) when at rest
   - Cholesterol: Cholesterol level (in mg/dl)
   - Fasting Blood Sugar: Whether fasting blood sugar is over 120 mg/dl
   - Resting ECG Results: Results of electrocardiogram while resting
   - Max Heart Rate: Maximum heart rate achieved
   - Exercise Induced Angina: Whether angina was induced by exercise
   - ST Depression: ST depression induced by exercise relative to rest
   - Slope: The slope of the peak exercise ST segment
   - Number of Major Vessels: Number of major vessels colored by flourosopy (0-3)
   - Thalassemia: A blood disorder that affects the body's ability to produce hemoglobin

2. The app will display predictions from each model and the ensemble model using gauge charts.
   - The gauge shows the probability of high risk (red portion).
   - The text below each gauge indicates the final prediction (Higher or Lower chance of heart attack).

3. Below the predictions, you can view the performance metrics for each model:
   - A bar chart comparing F1 Scores across all models.
   - Confusion matrices for each model, showing True Positives, True Negatives, False Positives, and False Negatives.
""")