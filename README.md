# CS 418 Heart Attack Prediction

### How to Navigate and Interpret the Notebooks

1. **Data_Cleaning_And_EDA.ipynb**:  
   This notebook covers the initial data preparation, cleaning, and exploratory data analysis (EDA). Here, we examined various features, visualized trends, and identified potential outliers. This exploration laid the groundwork for our outlier prediction approach and informed how we framed the overall regression problem.

2. **modeling.ipynb**:  
   This notebook details our experimentation with various regression models to determine the best approach for the pipeline. We tested multiple methods, ultimately selecting a regularized linear regression model as our baseline for consistent and interpretable results.

3. **novel_implementation.ipynb** (Part 1):  
   Here, we build, train, and evaluate a custom boosted and bagged regressor to serve as the foundation of our final pipeline. Midway, we analyze the model's performance and use residuals to identify neighborhoods with unusually high errors, noting an overlap with previously identified outlier neighborhoods.

4. **outlier_identification.ipynb**:  
   This notebook focuses on constructing an XGBoost classifier specifically to identify outlier neighborhoods. We then save this model, preparing it for integration in the final pipeline.

5. **novel_implementation.ipynb** (Part 2):  
   In this final step, we re-import the outlier detection model from the previous notebook, train a targeted regressor on the outlier neighborhoods, and integrate outlier detection into the full pipeline. We conclude by evaluating the final model's performance.

### How to Interpret the Frontend   

**app.py** (Streamlit):   
   Using Streamlit, we've created a way for users to understand the different steps we've taken in creating our model, and allow the users to test our model by inputting their own neighborhood.   
   Run using 'streamlit run app.py'

**.pkl files** -> these are just saved jobs of our plots and dataframes. Ignore