# Tourism Experience Analytics
### Classification, Prediction, and Recommendation System

## Project Overview

Tourism Experience Analytics is a data science and machine learning project that analyzes tourist experiences, predicts tourist ratings, classifies visiting modes, and recommends attractions.

The project uses Python, machine learning, data visualization, SQL, and Streamlit to explore tourism data and provide interactive analytical insights.

## Project Objectives

- Analyze tourist transactions and attraction ratings.
- Identify popular tourist attractions and destinations.
- Understand tourist visiting patterns.
- Predict tourist ratings using regression models.
- Predict tourist visiting modes using classification models.
- Recommend attractions using collaborative filtering.
- Build an interactive tourism analytics dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- SQLite
- Streamlit
- Joblib

## Project Features

## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png.png)

### Exploratory Data Analysis
![EDA](screenshots/eda.png.png)

### Rating Prediction
![Rating Prediction](screenshots/rating_prediction.png.png)

### Visit Mode Prediction
![Visit Mode](screenshots/visit_mode.png.png)

### Attraction Recommendation
![Recommendation](screenshots/recommendation.png.png)

### SQL Tourism Analysis
![SQL Tourism Analysis](screenshots/sql_analysis.png.png)


### 1. Dashboard
- Total transactions, tourists, and attractions.
- Average tourist rating.
- Popular attractions.
- Visiting mode analysis.
- Yearly and monthly trends.

### 2. Exploratory Data Analysis
- Top attractions.
- Average ratings.
- Visiting modes.
- Country and continent analysis.
- Yearly and monthly trends.
- Attraction types.
- Rating distribution.

### 3. Rating Prediction
Uses regression models to estimate tourist ratings between 1 and 5.

Models compared:
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

### 4. Visit Mode Classification
Predicts the likely visiting mode:
- Business
- Couples
- Family
- Friends
- Solo

Models compared:
- Logistic Regression
- Decision Tree
- Random Forest Classifier

### 5. Attraction Recommendation
Uses item-based collaborative filtering and cosine similarity to recommend attractions that a tourist has not previously rated.

### 6. SQL Tourism Analysis
Uses SQLite to store tourism data and execute analytical queries.

## Dataset Information

The project uses nine Excel datasets:

- City
- Continent
- Country
- Item
- Mode
- Region
- Transaction
- Type
- User

The merged master dataset contains 52,930 transaction records.

## Project Structure

```text
Tourism_Experience_Analytics/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   ├── City.xlsx
│   ├── Continent.xlsx
│   ├── Country.xlsx
│   ├── Item.xlsx
│   ├── Mode.xlsx
│   ├── Region.xlsx
│   ├── Transaction.xlsx
│   ├── Type.xlsx
│   └── User.xlsx
│
├── models/
│   ├── best_rating_model.pkl
│   ├── best_visiting_mode_model.pkl
│   └── tourism_recommendation_model.pkl
│
├── notebooks/
│   ├── 01_dataset_understanding.py
│   ├── 02_data_quality_check.py
│   ├── 03_data_cleaning_and_merging.py
│   ├── 04_exploratory_data_analysis.py
│   ├── 05_model_data_preparation.py
│   ├── 06_rating_prediction.py
│   ├── 07_visiting_mode_classification.py
│   ├── 08_recommendation_system.py
│   └── 09_sql_database.py
│
├── reports/
│   ├── charts/
│   ├── tourism_master_dataset.csv
│   ├── regression_model_results.csv
│   ├── classification_model_results.csv
│   └── tourism_analytics.db
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Tourism_Experience_Analytics
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

## Model Evaluation

The project compares multiple regression and classification algorithms using appropriate evaluation metrics.

Regression metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Classification metrics:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The models provide estimates and predictions based on the available dataset. Their results should not be treated as guaranteed real-world outcomes.

## Conclusion

This project demonstrates the application of data science and machine learning techniques to tourism analytics. It combines data preparation, exploratory analysis, predictive modeling, recommendation systems, SQL, and interactive visualization in one application.

## Author

**Tourism Experience Analytics Project**

Data Science | Machine Learning | Data Visualization

Built using Python, Scikit-learn, Plotly, SQLite, and Streamlit.
