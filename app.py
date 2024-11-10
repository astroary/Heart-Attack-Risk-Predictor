import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import matplotlib.patches as mpatches
from sklearn.linear_model import LinearRegression 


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
    ["Introduction", "Exploratory Data Analysis"]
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