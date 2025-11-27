📘 Chicago Crime Analysis (2014–2024)

A Data Science & Machine Learning Project using Python

📌 Project Overview

This project analyzes 11 years of Chicago crime data (2014–2024) using Python.
It includes:

Data cleaning & preprocessing

Exploratory Data Analysis (EDA)

Trend visualization

Crime hotspot detection using clustering

Machine learning models to predict crime type and arrest likelihood

Feature importance analysis

Saved trained models for future use

This project showcases real-world data science workflow, geospatial insights, and predictive modeling — ideal for portfolio or resume.

📂 Dataset

The dataset contains crime incidents recorded by the Chicago Police Department.
Columns used:

Date, Year, Month, Day, Hour, Weekday

Primary Type, Description

Location, District, Community Area, Ward

Latitude, Longitude

Domestic flag, Arrest flag

Data source: Crime & Consequence: A Metropolitan Dataset (Kaggle)
Years used: 2014 to 2024 (filtered from original 2001–2024 dataset)

🛠️ Technologies Used

Python 3.10+

pandas

matplotlib

scikit-learn

joblib

📁 Project Structure
crime-analytics/
│
├── data/
│     └── crime_2014_2024.xlsx
│
├── outputs/
│     ├── charts/
│     └── models/
│           ├── crime_type_model.pkl
│           └── arrest_model.pkl
│
├── src/
│     ├── load_data.py
│     ├── preprocess.py
│     ├── eda.py
│     ├── hotspot_analysis.py
│     ├── modeling.py
│     ├── utils.py
│
├── main.py
└── README.md

🔄 Data Preprocessing

Converted dates into usable time features

Extracted: Year, Month, Day, Hour, Weekday

Cleaned missing coordinates

Converted booleans into readable labels

Prepared final dataset for ML models

📊 Exploratory Data Analysis
✔ Crime by Year

Clear visualization of yearly crime trends from 2014–2024.

✔ Crime by Hour

Identifies peak crime hours (usually late afternoon/evening).

✔ Crime by District

Shows which districts experience the highest activity.

✔ Top 10 Crime Types

Most frequent offenses such as THEFT, BATTERY, CRIMINAL DAMAGE, etc.

✔ Domestic vs Non-Domestic

Donut chart showing share of domestic-related crimes.

✔ Arrest vs Non-Arrest

Pie chart visualizing the arrest rate.

🔥 Crime Hotspot Detection (KMeans Clustering)

Using latitude + longitude, KMeans clustering identifies high-crime zones.
These clusters provide a geospatial understanding of crime concentration across Chicago.

🤖 Machine Learning Models
1. Crime Type Prediction (Multi-Class Classification)

Model: Random Forest

Features: Hour, Month, District, Community Area

Target: Primary Type of crime

Notes:

Multi-class with 30+ categories

Imbalanced classes → lower precision for rare crimes

Expected accuracy: ~15–30%

2. Arrest Prediction (Binary Classification)

Model: Random Forest

Target: Arrest (Yes/No)

Accuracy Achieved: ~87%

Excellent performance since this is binary and less imbalanced.

Model Saving

Models saved into:

outputs/models/
   ├── crime_type_model.pkl
   └── arrest_model.pkl

📈 Feature Importance

A bar chart highlights which features influence predictions the most:

Hour of Day

District

Community Area

Month

These patterns help understand crime behavior in the city.

▶️ How to Run the Project
1. Install Dependencies
pip install pandas matplotlib scikit-learn openpyxl joblib

2. Run the Analysis
python main.py


All charts will be saved inside:

outputs/charts/


Models saved inside:

outputs/models/

🚀 Future Enhancements

Add crime forecasting using ARIMA or Prophet

Build an interactive dashboard using Streamlit

Add geospatial heatmaps with Folium or GeoPandas

Build API endpoints to return predictions

Deploy on web for users to analyze crime for any district

🏆 What This Project Demonstrates

Data cleaning and wrangling

Exploratory visualization

Geospatial analytics

Machine learning (classification models)

Model evaluation and feature engineering

Project structuring and model persistence

End-to-end data science workflow

💬 Contact

Feel free to connect if you'd like help improving or extending this project!
