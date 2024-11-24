import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.preprocessing import StandardScaler
import matplotlib.patches as mpatches
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.utils import resample
import matplotlib
import joblib

# print("streamlit:", st.__version__)
# print("pandas:", pd.__version__)
# print("numpy:", np.__version__)
# print("matplotlib:", matplotlib.__version__)
# print("seaborn:", sns.__version__)
# print("scikit-learn:", sklearn.__version__)
# print("joblib:", joblib.__version__)


def bagging_polynomial_regression(X, y, model_type=None, alpha=1.0, degree=2, num_estimators=10):
    """
    Implements bagging with polynomial regression.
    """
    models = []
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)

    # Choose model type based on input
    if model_type == 'ridge':
        base_model = Ridge(alpha=alpha)
    elif model_type == 'lasso':
        base_model = Lasso(alpha=alpha)
    else:
        base_model = LinearRegression()
    
    for i in range(num_estimators):
        # Bootstrap sample
        X_sample, y_sample = resample(X_poly, y)
        
        # Train model
        model = base_model
        model.fit(X_sample, y_sample)
        models.append(model)
    
    def predict(X_test):
        X_test_poly = poly.transform(X_test)
        predictions = np.array([model.predict(X_test_poly) for model in models])
        return predictions.mean(axis=0)
    
    return predict

def boosting_polynomial_regression(X, y, model_type=None, alpha=1.0, degree=2, 
                                 num_estimators=10, learning_rate=0.1):
    """
    Implements boosting with polynomial regression.
    """
    models = []
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    
    y_pred = np.zeros_like(y)
    
    for i in range(num_estimators):
        residuals = y - y_pred
        
        if model_type == 'ridge':
            model = Ridge(alpha=alpha)
        elif model_type == 'lasso':
            model = Lasso(alpha=alpha)
        else:
            model = LinearRegression()
        
        model.fit(X_poly, residuals)
        models.append(model)
        
        y_pred += learning_rate * model.predict(X_poly)
    
    def predict(X_test):
        X_test_poly = poly.transform(X_test)
        y_pred_test = np.zeros(X_test_poly.shape[0])
        
        for model in models:
            y_pred_test += learning_rate * model.predict(X_test_poly)
        
        return y_pred_test
    
    return predict

def average_bagging_boosting(bagging_model, boosting_model):
    """
    Averages predictions from bagging and boosting models.
    """
    def predict(X):
        bagging_predictions = bagging_model(X)
        boosting_predictions = boosting_model(X)
        return (bagging_predictions + boosting_predictions) / 2
    return predict

@st.cache_resource
def load_base_models():
    """
    Loads only the pre-trained models from files.
    """
    try:
        outlier_detector = joblib.load('outlier_classifier_model.joblib')
        return outlier_detector
    except Exception as e:
        st.error(f"Error loading base models: {str(e)}")
        return None

def initialize_prediction_models(X, y):
    """
    Initializes the prediction models with the current data.
    """
    # Create bagging and boosting models
    bagging_model = bagging_polynomial_regression(X, y, model_type="ridge", 
                                                alpha=10.0, degree=1, 
                                                num_estimators=100)
    
    boosting_model = boosting_polynomial_regression(X, y, model_type="ridge", 
                                                  alpha=10.0, degree=1, 
                                                  num_estimators=100, 
                                                  learning_rate=0.1)
    
    # Create averaged model
    averaged_model = average_bagging_boosting(bagging_model, boosting_model)
    
    return averaged_model

def make_prediction(X_pred, outlier_detector, data):
    """
    Makes a prediction for a single neighborhood using the current data.
    """
    # Prepare training data
    X_train = data.drop(columns=["Name", "Heart disease mortality rate (per 100000 population)", 
                                "Prescription opiate misuse rate (% of adults)"])
    y_train = data['Heart disease mortality rate (per 100000 population)'].values
    
    # Check if neighborhood is an outlier
    is_outlier = outlier_detector.predict(X_pred)[0]
    
    if is_outlier:
        # Get outlier data for training
        outlier_indices = outlier_detector.predict(X_train)
        X_outliers = X_train[outlier_indices == 1]
        y_outliers = y_train[outlier_indices == 1]
        
        # Train outlier-specific model
        outlier_model = bagging_polynomial_regression(X_outliers, y_outliers, 
                                                    model_type="ridge", alpha=10.0, 
                                                    degree=1, num_estimators=100)
        prediction = outlier_model(X_pred)[0]
    else:
        # Train standard model
        standard_model = initialize_prediction_models(X_train, y_train)
        prediction = standard_model(X_pred)
        
        if isinstance(prediction, np.ndarray):
            prediction = prediction[0]
    
    return prediction, is_outlier

@st.cache_resource
def load_models():
    """
    Loads all necessary models and creates the prediction pipeline.
    """
    # Load the outlier detection model
    outlier_model = joblib.load('outlier_classifier_model.joblib')
    
    # Initialize standard models with best parameters found during training
    X = data.drop(columns=["Name", "Heart disease mortality rate (per 100000 population)", 
                          "Prescription opiate misuse rate (% of adults)"])
    y = data['Heart disease mortality rate (per 100000 population)'].values
    
    # Create bagging and boosting models
    bagging_model = bagging_polynomial_regression(X, y, model_type="ridge", 
                                                alpha=10.0, degree=1, 
                                                num_estimators=100)
    
    boosting_model = boosting_polynomial_regression(X, y, model_type="ridge", 
                                                  alpha=10.0, degree=1, 
                                                  num_estimators=100, 
                                                  learning_rate=0.1)
    
    # Create averaged model
    averaged_model = average_bagging_boosting(bagging_model, boosting_model)
    
    # Create specialized model for outliers
    outlier_indices = outlier_model.predict(X)
    X_outliers = X[outlier_indices == 1]
    y_outliers = y[outlier_indices == 1]
    
    outlier_model_reg = bagging_polynomial_regression(X_outliers, y_outliers, 
                                                    model_type="ridge", alpha=10.0, 
                                                    degree=1, num_estimators=100)
    
    return outlier_model, averaged_model, outlier_model_reg

def final_pipeline(X):
    """
    Implements the final prediction pipeline.
    """
    # Load models
    outlier_detector, standard_model, outlier_model_reg = load_models()
    
    # Predict which neighborhoods are outliers
    outlier_predictions = outlier_detector.predict(X)
    
    # Separate data based on predictions
    mask = outlier_predictions.astype(bool)
    
    # Initialize predictions array
    predictions = np.zeros(len(X))
    
    # Make predictions for outliers and standard cases
    if np.any(mask):
        predictions[mask] = outlier_model_reg(X[mask])
    if np.any(~mask):
        predictions[~mask] = standard_model(X[~mask])
    
    return predictions

st.set_page_config(
    page_title="Chicago Heart Attack Risk Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    data = pd.read_csv("data.csv").drop(columns="Unnamed: 0")
    return data

# sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Introduction", "Exploratory Data Analysis", "Initial Model Experimentation", "Implementation", "Model Prediction"]

)

data = load_data()


#intro page
if page == "Introduction":
    st.title("Chicago Neighborhood Heart Attack Risk Analysis")
    st.write("""
    Welcome to our analysis of heart attack risk factors across Chicago neighborhoods. 
    This project analyzes various socioeconomic and health factors to predict heart attack 
    risks in different Chicago neighborhoods.
    
    ### Project Overview
    - Analysis of 77 Chicago neighborhoods
    - Multiple socioeconomic and health indicators
    - Machine learning models for risk prediction
    - Special focus on neighborhood-specific characteristics
    
    Use the sidebar to navigate through different aspects of our analysis.
    """)
    
    #sample of data AFTER cleaning
    st.subheader("Sample Data")
    st.dataframe(data.head())
    
    # basic stats
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Number of Neighborhoods", len(data))
    with col2:
        st.metric("Number of Features", len(data.columns) - 1)
    with col3:
        avg_heart_disease = data["Heart disease mortality rate (per 100000 population)"].mean()
        st.metric("Average Heart Disease Rate", f"{avg_heart_disease:.1f}")

elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    
    # income vs heart disease
    st.header("1. Income and Heart Disease Relationship")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # scatter plot with regression
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.regplot(x='Median household income', 
                   y='Heart disease mortality rate (per 100000 population)', 
                   data=data, 
                   scatter_kws={'alpha':0.5})
        plt.title('Income vs Heart Disease Mortality with Trend Line')
        plt.xlabel('Median Household Income')
        plt.ylabel('Heart Disease Mortality Rate')
        st.pyplot(fig)
        plt.close()
        
        st.markdown("""
        A clear negative correlation exists between median household income and heart disease mortality rates.
        This fundamental relationship guides much of our subsequent analysis.
        """)
    
    with col2:
        # box plot for income vs heart disease (shows outliers)
        data['Income Quantile'] = pd.qcut(data['Median household income'], 
                                        q=4, 
                                        labels=['Q1 (Lowest)', 'Q2', 'Q3', 'Q4 (Highest)'])
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.boxplot(x='Income Quantile', 
                   y='Heart disease mortality rate (per 100000 population)', 
                   data=data)
        plt.title('Heart Disease Mortality Rate by Income Quartiles')
        plt.xlabel('Income Quartile')
        plt.ylabel('Heart Disease Mortality Rate')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close()
        
        st.markdown("""
        The box plot reveals clear stratification of heart disease risk by income quartile,
        with notably higher variance in lower income groups.
        """)

    #shows the income quartiles from above but only the averages
    st.header("2. Detailed Income Stratification")
    
    quantile_grouped = data.groupby('Income Quantile')['Heart disease mortality rate (per 100000 population)'].mean()
    
    fig, ax = plt.subplots(figsize=(5, 3))
    quantile_grouped.plot(kind='bar', color='skyblue')
    plt.title('Average Heart Disease Mortality Rate by Income Quantiles')
    plt.xlabel('Income Quantile')
    plt.ylabel('Average Mortality Rate')
    plt.xticks(rotation=45)
    st.pyplot(fig)
    plt.close()
    
    st.markdown("""
    This bar plot shows the average mortality rates across income quartiles,
    demonstrating a consistent decrease in mortality as neighborhood income increases.
    """)

    # analysis of outliers
    st.header("3. Outlier Analysis")
    
    X = data[['Median household income']].values
    y = data['Heart disease mortality rate (per 100000 population)'].values
    reg = LinearRegression().fit(X, y)
    predicted = reg.predict(X)
    residuals = y - predicted
    threshold = 56

    # scatter plot with outliers
    fig, ax = plt.subplots(figsize=(6, 4))
    
    plt.scatter(data['Median household income'], 
               data['Heart disease mortality rate (per 100000 population)'],
               alpha=0.6,
               label='Data Points')
    
    sorted_income = np.sort(data['Median household income'].values)
    sorted_income_reshaped = sorted_income.reshape(-1, 1)
    plt.plot(sorted_income, 
             reg.predict(sorted_income_reshaped),
             color='red',
             label='Trend Line')
    
    high_outliers = residuals > threshold
    low_outliers = residuals < -threshold
    
    plt.scatter(data[high_outliers]['Median household income'],
               data[high_outliers]['Heart disease mortality rate (per 100000 population)'],
               color='blue',
               s=100,
               label='Higher Than Expected')
    
    plt.scatter(data[low_outliers]['Median household income'],
               data[low_outliers]['Heart disease mortality rate (per 100000 population)'],
               color='green',
               s=100,
               label='Lower Than Expected')
    
    plt.title('Income vs Heart Disease Mortality with Outliers')
    plt.xlabel('Median Household Income')
    plt.ylabel('Heart Disease Mortality Rate')
    plt.legend()
    st.pyplot(fig)
    plt.close()

    # Residual Analysis
    st.header("4. Residual Analysis")
    
    fig, ax = plt.subplots(figsize=(6, 3))
    plt.scatter(predicted, residuals)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.title('Residual Plot')
    plt.xlabel('Predicted Heart Disease Mortality Rate')
    plt.ylabel('Residuals')
    st.pyplot(fig)
    plt.close()

    # Feature Correlation Analysis
    st.header("5. Feature Correlation Analysis")
    
    numeric_data = data.select_dtypes(include=[np.number])
    correlation_matrix = numeric_data.corr()
    
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(correlation_matrix,
                cmap='coolwarm',
                center=0,
                annot=False)
    plt.title('Feature Correlation Heatmap')
    st.pyplot(fig)
    plt.close()

    # Top and bottom correlations visualization
    st.header("6. Most Important Correlations")
    
    heart_disease_corr = correlation_matrix['Heart disease mortality rate (per 100000 population)']
    sorted_corr = heart_disease_corr.abs().sort_values(ascending=False)
    
    top_n = 11  
    bottom_n = 9
    top_corr = sorted_corr[1:top_n+1]
    bottom_corr = sorted_corr.tail(bottom_n)
    combined_corr = pd.concat([top_corr, bottom_corr])
    
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['skyblue'] * top_n + ['lightcoral'] * bottom_n
    combined_corr.plot(kind='bar', color=colors)
    plt.title('Most and Least Correlated Features with Heart Disease Mortality')
    plt.xlabel('Features')
    plt.ylabel('Absolute Correlation')
    plt.xticks(rotation=90)
    
    # legend
    top_patch = mpatches.Patch(color='skyblue', label=f'Top {top_n} Correlated')
    bottom_patch = mpatches.Patch(color='lightcoral', label=f'Bottom {bottom_n} Correlated')
    plt.legend(handles=[top_patch, bottom_patch])
    
    st.pyplot(fig)
    plt.close()
    
    st.markdown("""
    This analysis reveals the features most strongly associated with heart disease mortality:
    - Strong positive correlations with poverty and crime-related metrics
    - Strong negative correlations with education and income measures
    - Weaker correlations with certain health behaviors and environmental factors
    """)
    
    # outlier neighborhoods
    st.header("7. Detailed Neighborhood Analysis")
    
    outliers_high = data[residuals > threshold]
    outliers_low = data[residuals < -threshold]
    
    st.subheader("Neighborhoods with Unexpectedly High Mortality Rates")
    st.dataframe(outliers_high[['Name', 'Median household income', 
                               'Heart disease mortality rate (per 100000 population)']].reset_index(drop=True))
    
    st.subheader("Neighborhoods with Unexpectedly Low Mortality Rates")
    st.dataframe(outliers_low[['Name', 'Median household income', 
                              'Heart disease mortality rate (per 100000 population)']].reset_index(drop=True))

    st.markdown("""
    These outlier neighborhoods are particularly interesting as they deviate significantly
    from the expected relationship between income and heart disease mortality. They will
    require special consideration in our modeling approach.
    """)
elif page == 'Initial Model Experimentation':
    st.title("Initial Model Experimentation")

    st.header('1. Normalize data by testing different scalars')
    code = '''scaler = MinMaxScaler(feature_range=(1, 100))
    # Fit and transform the DataFrame
    df_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
            '''
    st.markdown("""
                ### Min-Max Scalar

                Useful for transforming data to a fixed range, ideal for bounded data or neural networks 
                """)
    st.code(code, language="python")
    st.markdown("""The transformed data""")
    data = pd.read_csv("data.csv").drop(columns = "Unnamed: 0")
    X = data.drop(columns = ["Name", "Heart disease mortality rate (per 100000 population)", "Prescription opiate misuse rate (% of adults)"])

    # Make sure no NAN values
    nan_counts = X.isnull().sum()
    nan_counts_with_data = nan_counts[nan_counts > 0]
    Y = data['Heart disease mortality rate (per 100000 population)'].values
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(1, 100))

    # Fit and transform the DataFrame
    df_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    st.dataframe(df_scaled[:5])

    st.markdown("""
                ### Standard Scalar 
                Useful for **normally distributed** data, centers around mean and standard deviation""")

    code = '''
        scaler = StandardScaler()
        X_scaled_standard = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        '''
    st.code(code, language="python")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled_standard = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    st.dataframe(X_scaled_standard[:3])

    st.markdown("""
                ### Robust Scalar
                
                This scales based on **median** and **interquartile range**, making it robust to _**outliers**_
                """)
    code =  '''
            scaler = RobustScaler()
            X_scaled_robust = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
            '''
    st.code(code, language="python")
    from sklearn.preprocessing import RobustScaler

    scaler = RobustScaler()
    X_scaled_robust = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    st.dataframe(X_scaled_robust[:3])
    # results
    st.markdown("### Best MSE Score")
    results = {"Standard Scalar": 4151.873028, "Robust Scalar": 4151.873028, "Min-Max Scalar": 3297.281556}
    col1,col2,col3 = st.columns(3)
    with col1:
        st.metric("Standard Scalar", results["Standard Scalar"], "Our preference")
    with col2:
        st.metric("Robust Scalar", results["Robust Scalar"])
    with col3:
        st.metric("Min-Max Scalar", results["Min-Max Scalar"])
    st.header("2. Evaluate models with Scalers")

    result_eval_models_with_scalars = joblib.load("results_df.pkl")
    st.markdown(""">First, we evaluated a ***Linear Regression*** model with the three scalars by creating pipelines, performing cross-validation grid searches for optimal hyperparameters. It compares training and validation errors to determine status of overfit or underfit, as seen below""")
    st.write(result_eval_models_with_scalars)

    st.header("3. Polynomial Model Evaluation")

    st.markdown("""
                >We then evaluated a polynomial regression model with different degrees using *GridSearchCV*
                """) 
    st.write("Code snippet")
    st.code('''# Define the model pipeline with PolynomialFeatures and LinearRegression
    pipeline = Pipeline([
        ('poly', PolynomialFeatures()),  
        ('scaler', StandardScaler()),    # Optional scaling
        ('model', LinearRegression())
    ])
    
    # Define the parameter grid to test different polynomial degrees
    param_grid = {
        'poly__degree': degrees
    }

    # Set up GridSearchCV with MSE scoring
    grid_search = GridSearchCV(estimator=pipeline, param_grid=param_grid, cv=cv_folds, scoring='neg_mean_squared_error', return_train_score=True)
    
    # Fit the grid search to find the best parameters
    grid_search.fit(X, y)
    
    # Loop through each tested degree and assess fit''', language="python")

    st.markdown("##### Results")
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(joblib.load("results_df_poly.pkl"))
    with col2:
        st.markdown("""
                    ##### This is not underfitting even though it says it is. Since the training MSE is low and the validation MSE is high, it must be learning the noise
                    > The actual value for **Mean Train MSE** is not 0 but a low float close to 0.
                    """)
    
    st.header("4. Lasso and Ridge Regression + alpha tuning")

    
    st.header("5. Support Vector Regression")
    st.markdown("""#### We then built a SVR model and pipeline to see if we can get better performance. We also want to test the linear relation hypothesis""")
    st.code('''def build_and_train_svr_pipeline(X, y, cv_folds=5):
    """
    Builds and trains a pipeline for SVR with feature scaling and hyperparameter tuning.
    
    Parameters:
    - X: The feature matrix (DataFrame or array).
    - y: The target array.
    - cv_folds: Number of cross-validation folds.
    
    Returns:
    - best_model: The trained SVR model with the best parameters.
    - results_df: DataFrame with cross-validation results.
    """''', language="python")
    st.markdown("#### Result for best SVR Model")
    st.write(joblib.load("best_svr_model.pkl"))
    st.markdown("### Both SVR and LR perform best on linear transformations, meaning that the correlations are most probably linear. However, SVR does not seem to perform better than regression with regularization")
    st.header("6. More testing")
    st.markdown("""#### We built another pipeline, this time with decision tree ensemble (XGBoost)""")
    st.code('''def build_and_train_gradient_boosting_pipeline(X, y, cv_folds=5):
    """
    Builds and trains a pipeline for Gradient Boosting with feature scaling and hyperparameter tuning.
    
    Parameters:
    - X: The feature matrix (DataFrame or array).
    - y: The target array.
    - cv_folds: Number of cross-validation folds.
    
    Returns:
    - best_model: The trained Gradient Boosting model with the best parameters.
    - results_df: DataFrame with cross-validation results.
    """''', language="python")
    st.markdown("#### Results")
    st.write(joblib.load("best_xgb_model.pkl"))
    st.write(joblib.load("results_df_xgb.pkl"))  
    st.header("7. Conclusion")
    st.markdown("""### The XGBoost model does not perform as well as linear regression or SVR. In conclusion, we will be utilizing linear regression with lasso regularization with high alpha for the next step, which is to fine tune the model and increase it's performance via custom boosting and bagging.""")
elif page == 'Implementation':
    # Set Streamlit page config
    # st.set_page_config(page_title="Data Science Project", layout="wide")

    # Page Title
    st.title("Implementation")

    # Section: Bagging and Boosting
    st.header("Bagging and Boosting Models")
    st.write("Here, we build, train, and evaluate a custom boosted and bagged regressor to serve as the foundation of our final pipeline. Midway, we analyze the model's performance and use residuals to identify neighborhoods with unusually high errors, noting an overlap with previously identified outlier neighborhoods.")

    st.subheader("Bagging")
    st.write("""
    Bagging (Bootstrap Aggregating) is an ensemble learning technique that improves model performance 
    by combining predictions from multiple models trained on different subsets of the data. 
    Each model is trained independently, and their outputs are aggregated (e.g., via averaging or voting, we chose to average). 
    This reduces variance and prevents overfitting. We used 100 estimators and a degree of 1 for the polynomial regression model.
    """)
    # col1, col2 = st.columns(2)
    
    st.markdown(">Our algorithm is as follows:")
    st.code('''def bagging_polynomial_regression(X, y, model_type = None, alpha = 1.0, degree=2, num_estimators=10):
    """
    Implements bagging with polynomial regression.
    
    Parameters:
    - X: Feature matrix.
    - y: Target vector.
    - degree: Degree of polynomial features.
    - num_estimators: Number of models in the ensemble.
    
    Algorithm:
            1. Transform the data with PolynomialFeatures
            2. Choose model based on input [Ridge, Lasso, Linear(Default)]
            3. Train the model on the data (num_estimators times)
    Returns:
    - A function that can be used to make predictions. The average of all models is taken
    """''')
    
    st.subheader("Bagging Model Results")
    bagging_plot = joblib.load("bagging_plot.pkl")
    st.write(bagging_plot)
    st.metric("MSE Score", "~350-450", "Our target was 1180, we beat it by a considerable amount")
    
    
    st.subheader("Boosting")
    st.write("""
    Boosting is an iterative ensemble technique where models are trained sequentially. 
    Each model learns to correct the errors made by its predecessor. The final prediction is a weighted 
    combination of all models, making the approach more focused on difficult-to-predict cases and reducing bias.
    """)
    st.markdown(">Our algorithm is as follows:")
    st.code('''def boosting_polynomial_regression(X, y, model_type=None, alpha=1.0, degree=2, num_estimators=10, learning_rate=0.1):
    """
    Implements boosting with polynomial regression.
    
    Parameters:
    - X: Feature matrix.
    - y: Target vector.
    - model_type: 'ridge' for Ridge regression, 'lasso' for Lasso regression, or None for linear regression.
    - alpha: Regularization strength (only applicable for Ridge or Lasso).
    - degree: Degree of polynomial features.
    - num_estimators: Number of boosting rounds (models in the ensemble).
    - learning_rate: Step size for each boosting round.
            
    Algorithm:
            1. Initialze the prediciton with 0s
            2. N-estimator times, calculate residuals (true - last prediction)
            3. Fit a model to the residuals, append model
            4. update prediction with model prediction * learning rate
            5. repeat 2-4 N-estimator times

    Returns:
    - A function that can be used to make predictions.
    """''')
    st.subheader("Boosting Model Results")
    booster_plot = joblib.load("booster_plot.pkl")
    st.write(booster_plot)
    st.metric("MSE Score", "~1000", "Our target was 1180 or below")
    # Section: combining models 
    st.header("Averaging Models")
    st.write("""Here, we get predictions from both models and take the average of those predictions""")
    
    st.code('''def average_bagging_boosting(bagging_model, boosting_model):
    def evaluate(X):
        # Get predictions from both models
        bagging_predictions = bagging_model(X)
        boosting_predictions = boosting_model(X)
        
        # Average the predictions
        averaged_predictions = (bagging_predictions + boosting_predictions) / 2
        
        
        return averaged_predictions
    
    return evaluate''')

    st.subheader("Averaged Model Results")
    average_plot = joblib.load("averaged_plot.pkl")
    st.write(average_plot)
    st.metric("Cross Validated MSE", "592.25", "Acheived target MSE of 700")

    sorted_neighborhoods = joblib.load("residuals.pkl")
    st.markdown("> The neighborhoods with the highest residuals are as follows:")
    st.write(sorted_neighborhoods.head(12))

    """ ------------------------------------------------------------"""
    """HERE STARTS ARYAN'S PART"""
    """ ------------------------------------------------------------"""
    st.header("Outlier Pipelining") ## Aryan's part
    # Load the data and check for 'Outlier' column
    data = load_data()
    # // was having error here so had to recreate the outlier neighbourhoods list from the .ipynb
    if 'Outlier' not in data.columns:
        outlier_neighborhoods = [
            "South Lawndale", "Brighton Park", "Gage Park", "Armour Square", "Hermosa",
            "Kenwood", "McKinley Park", "Lower West Side", "Loop", "West Elsdon", "O'Hare", "Hyde Park"
        ]
        data['Outlier'] = data['Name'].isin(outlier_neighborhoods).astype(int)

    # Load the classifier model and scaler
    gb_classifier = joblib.load("outlier_classifier_model.joblib")
    scaler = joblib.load("scaler.joblib")

    # Preprocess the data
    features = data.drop(columns=["Name", "Outlier", "Heart disease mortality rate (per 100000 population)", 
                                   "Prescription opiate misuse rate (% of adults)", "Unnamed: 0"], errors="ignore")
    scaled_features = scaler.transform(features)

    # Make predictions
    predictions = gb_classifier.predict(scaled_features)
    data["Predicted Outlier"] = predictions

    # About the Classifier
    st.markdown("""
    ## About the Classifier Model
    The Gradient Boosting classifier helps us identify neighborhoods as outliers or non-outliers
    based on socioeconomic and health indicators. We trained it on labeled data
    using features like income, health statistics, and demographics.
    """)

    st.markdown("### Feature Importance")
    importances = gb_classifier.feature_importances_
    feature_names = features.columns
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False)

    # New visualization i created for the top 8 most important feature/stats seen of significance
    filtered_importance_df = importance_df[importance_df["Importance"] > 0.01]

    st.markdown("Below is a visualization of the most important features used by the classifier to make predictions. We’ve filtered out features with very low importance to focus on what matters most.")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=filtered_importance_df, palette="Purples_r")
    plt.title("Feature Importances (Filtered)")
    st.pyplot(fig)

    # Predicted Outliers and Non-Outliers
    st.markdown("### Model Performance")
    st.write("Let’s look at the model’s predictions:")

    st.subheader("Predicted Outliers")
    outliers = data[data["Predicted Outlier"] == 1]
    st.dataframe(outliers[["Name", "Median household income", "Heart disease mortality rate (per 100000 population)"]])

    st.subheader("Predicted Non-Outliers")
    non_outliers = data[data["Predicted Outlier"] == 0]
    st.dataframe(non_outliers[["Name", "Median household income", "Heart disease mortality rate (per 100000 population)"]])

    st.subheader("Confusion Matrix and Classification Report")
    from sklearn.metrics import confusion_matrix, classification_report
    # pred
    y_true = data["Outlier"]
    conf_matrix = confusion_matrix(y_true, predictions)
    classification_report_str = classification_report(y_true, predictions, target_names=["Non-Outlier", "Outlier"])

    # confusion Matrix Visualization
    st.markdown("Here is a visualization of the confusion matrix that shows how well our model performed:")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-Outlier", "Outlier"], yticklabels=["Non-Outlier", "Outlier"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    st.pyplot(fig)

    # classification Report
    st.markdown("And here’s the classification report, summarizing precision, recall, and F1 scores:")
    st.text(classification_report_str)

    # explanation of Confusion Matrix
    st.markdown("""
    ### Confusion Matrix Interpretation:
    - **True Positives (TP)**: Neighborhoods correctly identified as outliers.
    - **True Negatives (TN)**: Neighborhoods correctly identified as non-outliers.
    - **False Positives (FP)**: Non-outlier neighborhoods misclassified as outliers.
    - **False Negatives (FN)**: Outlier neighborhoods misclassified as non-outliers.
    
    By understanding these metrics, we can identify where our model excels and where it needs improvement.
    """)

    st.markdown("### Misclassified Neighborhoods")
    st.markdown("Let’s explore the neighborhoods where the model made errors:")

    st.subheader("False Positives (Non-Outliers Misclassified as Outliers)")
    false_positives = data[(data["Outlier"] == 0) & (data["Predicted Outlier"] == 1)]
    st.dataframe(false_positives[["Name", "Median household income", "Heart disease mortality rate (per 100000 population)"]])

    st.subheader("False Negatives (Outliers Misclassified as Non-Outliers)")
    false_negatives = data[(data["Outlier"] == 1) & (data["Predicted Outlier"] == 0)]
    st.dataframe(false_negatives[["Name", "Median household income", "Heart disease mortality rate (per 100000 population)"]])

    st.markdown("""
    ### Summary
    We’ve successfully analyzed the classifier’s performance and identified neighborhoods of interest. By examining misclassified neighborhoods, we can improve our model further by adding more relevant features or adjusting its parameters.
    """)
elif page == "Model Prediction":
    st.title("Heart Attack Risk Prediction")
    # Introduction
    st.write("""
    This section allows you to see how our model predicts heart attack risk for Chicago neighborhoods. 
    The prediction process involves multiple sophisticated steps:
    1. Feature analysis and preprocessing
    2. Outlier detection
    3. Specialized prediction based on neighborhood characteristics
    """)
    
    # Load the outlier detector model
    outlier_detector = load_base_models()
    
    if outlier_detector is None:
        st.error("Could not load required models. Please check the model files.")
    else:
        # Create two columns for input and visualization
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Input Neighborhood Data")
            
            # Load neighborhood names for dropdown
            neighborhoods = data['Name'].unique()
            selected_neighborhood = st.selectbox(
                "Select a neighborhood:",
                neighborhoods
            )
            
            # Show current statistics for selected neighborhood
            if selected_neighborhood:
                st.write("Current Statistics:")
                neighborhood_data = data[data['Name'] == selected_neighborhood].iloc[0]
                
                # Display key metrics
                metrics = {
                    "Median Income": f"${neighborhood_data['Median household income']:,.0f}",
                    "College Graduation Rate": f"{neighborhood_data['College graduation rate (% of residents)']:.1f}%",
                    "Poverty Rate": f"{neighborhood_data['Poverty rate (% of residents)']:.1f}%",
                    "Current Heart Disease Rate": f"{neighborhood_data['Heart disease mortality rate (per 100000 population)']:.1f}"
                }
                
                for metric, value in metrics.items():
                    st.metric(metric, value)
        
        with col2:
            st.subheader("Prediction Process")
            
            if selected_neighborhood:
                # Get the feature vector for the selected neighborhood
                X_pred = data[data['Name'] == selected_neighborhood].drop(
                    columns=["Name", "Heart disease mortality rate (per 100000 population)", 
                            "Prescription opiate misuse rate (% of adults)"]
                )
                
                # Create tabs for different stages of prediction
                tab1, tab2, tab3 = st.tabs(["1. Outlier Detection", "2. Model Selection", "3. Final Prediction"])
                
                # Make prediction
                try:
                    prediction, is_outlier = make_prediction(X_pred, outlier_detector, data)
                    
                    with tab1:
                        st.write("First, we determine if this neighborhood has unique characteristics:")
                        if is_outlier:
                            st.warning("This neighborhood has been identified as having unique characteristics "
                                     "that require special consideration in our model.")
                        else:
                            st.success("This neighborhood follows typical patterns and will use our standard "
                                     "prediction pipeline.")
                    
                    with tab2:
                        if is_outlier:
                            st.write("Using specialized model for unique neighborhoods...")
                            prediction_model = "Outlier-Specific Model"
                        else:
                            st.write("Using ensemble of bagging and boosting models...")
                            prediction_model = "Standard Ensemble Model"
                        
                        st.info(f"Selected Model: {prediction_model}")
                    
                    with tab3:
                        # Calculate the difference from current rate
                        current_rate = neighborhood_data['Heart disease mortality rate (per 100000 population)']
                        difference = prediction - current_rate
                        
                        # Display prediction with color coding
                        st.metric(
                            "Predicted Heart Disease Rate (per 100,000 population)",
                            f"{prediction:.1f}",
                            f"{difference:+.1f} from current rate",
                            delta_color="inverse"
                        )
                        
                        # Risk category
                        risk_category = "High" if prediction > 200 else "Medium" if prediction > 150 else "Low"
                        st.write(f"Risk Category: **{risk_category}**")
                        
                        # Confidence visualization
                        st.write("Prediction Confidence:")
                        confidence_score = min(100, max(0, 100 - abs(difference)/2))
                        st.progress(confidence_score/100)
                        
                        # Key factors influencing prediction
                        st.write("Key Factors Influencing This Prediction:")
                        key_features = ["Median household income", 
                                      "College graduation rate (% of residents)",
                                      "Poverty rate (% of residents)"]
                        
                        for feature in key_features:
                            value = neighborhood_data[feature]
                            avg_value = data[feature].mean()
                            diff = ((value - avg_value) / avg_value) * 100
                            
                            st.write(f"- {feature}: {value:.1f} "
                                    f"({'above' if diff > 0 else 'below'} average by {abs(diff):.1f}%)")
                
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
else:
    # Your existing code for other pages
    pass

# from sklearn.linear_model import Lasso, Ridge

# def evaluate_polynomial_models(X, y, degrees, cv_folds=5, alphas=[0.1, 1.0, 10.0]):
#     """
#     Evaluates polynomial regression models with different degrees and regularization using GridSearchCV.
    
#     Parameters:
#     - X: The feature matrix (DataFrame or array).
#     - y: The target array.
#     - degrees: List of polynomial degrees to evaluate.
#     - cv_folds: Number of cross-validation folds.
#     - alphas: List of regularization strengths to test for Lasso and Ridge.
    
#     Returns:
#     - DataFrame with the degree, regularization type, best train MSE, best validation MSE, and fit assessment.
#     """, language="python")
#     st.markdown(">The goal is the same as before: to determine fit status, but this time with Lasso and Ridge regression models with corresponding alpha values")
#     st.markdown("""#### Results""")
#     col1,col2 = st.columns(2)
#     with col1:
#         st.dataframe(joblib.load("results_df_ridge_lasso.pkl").sort_values(by = "Mean Validation MSE"))
#     with col2:
#         st.markdown("""#### We noted that degree 1 (standard linear regression) outperforms the other degrees. This suggests that relationships are mostly linear, but we need to do more testing with different models """)
#         st.markdown("""> We also tested with just the top correlated features as well as more alpha values for Lasso and Ridge regression models. The results still show that degree 1 is the best fit""")
    
#     st.header("5. Support Vector Regression")
#     st.markdown("""#### We then built a SVR model and pipeline to see if we can get better performance. We also want to test the linear relation hypothesis""")
#     st.code('''def build_and_train_svr_pipeline(X, y, cv_folds=5):
#     """
#     Builds and trains a pipeline for SVR with feature scaling and hyperparameter tuning.
    
#     Parameters:
#     - X: The feature matrix (DataFrame or array).
#     - y: The target array.
#     - cv_folds: Number of cross-validation folds.
    
#     Returns:
#     - best_model: The trained SVR model with the best parameters.
#     - results_df: DataFrame with cross-validation results.
#     """''', language="python")
#     st.markdown("#### Result for best SVR Model")
#     st.write(joblib.load("best_svr_model.pkl"))
#     st.markdown("### Both SVR and LR perform best on linear transformations, meaning that the correlations are most probably linear. However, SVR does not seem to perform better than regression with regularization")
#     st.header("6. More testing")
#     st.markdown("""#### We built another pipeline, this time with decision tree ensemble (XGBoost)""")
#     st.code('''def build_and_train_gradient_boosting_pipeline(X, y, cv_folds=5):
#     """
#     Builds and trains a pipeline for Gradient Boosting with feature scaling and hyperparameter tuning.
    
#     Parameters:
#     - X: The feature matrix (DataFrame or array).
#     - y: The target array.
#     - cv_folds: Number of cross-validation folds.
    
#     Returns:
#     - best_model: The trained Gradient Boosting model with the best parameters.
#     - results_df: DataFrame with cross-validation results.
#     """''', language="python")
#     st.markdown("#### Results")
#     st.write(joblib.load("best_xgb_model.pkl"))
#     st.write(joblib.load("results_df_xgb.pkl"))  
#     st.header("7. Conclusion")
#     st.markdown("""### The XGBoost model does not perform as well as linear regression or SVR. In conclusion, we will be utilizing linear regression with lasso regularization with high alpha for the next step, which is to fine tune the model and increase it's performance via custom boosting and bagging.""")

