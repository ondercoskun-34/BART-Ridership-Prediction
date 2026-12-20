# 🚆 BART Ridership Prediction

## 📌 Project Overview

This project analyzes San Francisco BART passenger data
from 2016–2017 and develops a machine learning model
to predict passenger volume between stations.

## 📊 Data Analysis

- Busiest BART stations
- Least popular routes
- Hourly and daily passenger distribution
- Late-night ridership
- Weekday and weekend comparison
- Geographical distances between stations

## 🤖 Machine Learning

Nine regression algorithms were evaluated.
XGBoost was selected based on R² and RMSE performance.

| Metric | Result |
|--------|--------|
| R² | 0.9223 |
| RMSE | 12.93 |
| MAE | 6.16 |

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Geopy
- Scikit-learn
- XGBoost
- Streamlit

## 🌐 Streamlit Application

An interactive application for predicting average
passenger volume between BART stations on weekdays
during the evening hours of 17:00–19:59.

## 📁 Dataset

13,285,207 records and 46 stations.

Data period: January 2016 – May 3, 2017.

[Kaggle BART Ridership Dataset](https://www.kaggle.com/datasets/saulfuh/bart-ridership)

## 🚀 Run Locally

    pip install -r requirements.txt
    streamlit run app.py

## 👨‍💻 Developer

Önder Coşkun
