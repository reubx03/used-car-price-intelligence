# AutoPulse — Used Car Price Intelligence

**An interactive machine learning application for estimating used-car selling prices.**

AutoPulse uses supervised machine learning to predict used-car prices based on vehicle specifications, usage, and ownership details. It combines exploratory data analysis, regression modelling, and interactive data visualization in a Streamlit application, deployed on AWS EC2.

## Overview

The objective of this project is to develop a data-driven system that estimates the selling price of a used vehicle using its key characteristics.

The project follows a complete machine learning workflow, from data exploration and preprocessing to model development, evaluation, application development, and cloud deployment.

## Application Preview

### Price Prediction
![Price Prediction](assets/price-prediction.png)

### Market Insights
![Market Insights](assets/market-insights.png)
![Price trends by fuel type and manufacturing year](assets/market-trends.png)

## Key Features

- **Price Prediction:** Estimate used-car selling prices using a trained Random Forest model.
- **Market Insights:** Explore price distributions, fuel-type comparisons and year-wise price trends.
- **Interactive Visualizations:** Analyze patterns using Plotly charts.
- **Model Comparison:** Evaluate and compare multiple regression algorithms.
- **Cloud Deployment:** Deployed on AWS EC2 and accessed through a web browser.

## Dataset

| Attribute | Details |
|---|---|
| Original Records | 4,340 |
| Cleaned Records | 3,577 |
| Features | 8 original columns |
| Missing Values | 0 |
| Duplicate Records Remaining | 0 |
| Target Variable | `selling_price` |

The dataset contains information about vehicle names, manufacturing years, selling prices, kilometres driven, fuel types, seller types, transmission types, and ownership history.

Feature engineering was performed to extract vehicle brands from the original vehicle names.

## Machine Learning

Three regression algorithms were trained and evaluated:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Model Performance

| Model | MAE (₹) | RMSE (₹) | R² |
|---|---:|---:|---:|
| Linear Regression | 179,642.89 | 384,722.69 | 0.54 |
| Decision Tree | 198,734.06 | 473,873.48 | 0.30 |
| **Random Forest** | **158,827.69** | **367,979.71** | **0.58** |

**Selected Model: Random Forest Regressor**

Random Forest achieved the best overall results among the three evaluated models, with the lowest MAE and RMSE and the highest R² score.

*These are the initial evaluation results. Further cross-validation and hyperparameter tuning are planned.*

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Application | Streamlit |
| Model Persistence | Joblib |
| Deployment | AWS EC2 |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/reubx03/used-car-price-intelligence.git
cd used-car-price-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal to access AutoPulse.

## Project Structure

```text
used-car-price-intelligence/
│
├── app/                 # Streamlit application
├── assets/              # Application screenshots
├── data/
│   ├── raw/             # Original dataset
│   └── processed/       # Cleaned dataset
├── models/              # Trained ML models
├── notebooks/           # EDA and ML experiments
├── reports/             # Project reports
├── src/                 # Supporting source code
├── .streamlit/          # Application configuration
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducible Training Pipeline

The reusable implementation is in `src/`:

- `data_preprocessing.py`: load the original CSV, remove exact duplicates, and save the cleaned CSV.
- `feature_engineering.py`: extract the vehicle brand and build the preprocessing transformer.
- `train.py`: train Linear Regression, Decision Tree, and Random Forest pipelines; evaluate them; save model files and a metrics CSV.
- `evaluate.py`: calculate MAE, RMSE, and R².

### Dataset Setup

Download the original **CAR DETAILS FROM CAR DEKHO.csv** file and place it at:

```text
data/raw/CAR DETAILS FROM CAR DEKHO.csv
```

A public copy of the dataset is available at:
https://raw.githubusercontent.com/chandanverma07/DataSets/master/CAR%20DETAILS%20FROM%20CAR%20DEKHO.csv

Then recreate the cleaned dataset and train the models:

```bash
python -m src.train --from-raw
```

If you already have the cleaned dataset and only want to retrain:

```bash
python -m src.train
```

The training script saves the three model pipelines, `models/best_model.pkl`, and `reports/metrics/model_comparison.csv`.

### Run Checks

Install development dependencies with:

```bash
pip install -r requirements-dev.txt
```

Run tests:

```bash
python -m pytest
```

## Deployment

AutoPulse was deployed on an AWS EC2 instance and accessed through a web browser on port 8501. See [DEPLOYMENT_AWS.md](DEPLOYMENT_AWS.md) for the deployment steps. The Streamlit app uses the saved model and the cleaned CSV, so both must be present on the server.

> The live instance is not kept running continuously. The screenshots above show the deployed application.

## Future Improvements

- Cross-validation and hyperparameter tuning.
- Feature engineering (for example, vehicle age derived from manufacturing year).
- Handling the skewed price distribution (for example, with a log transformation of the target).
- Adding more informative features to improve prediction accuracy on higher-priced vehicles.

## Author

**Reuben Mathew Tharakan**

B.Tech — Artificial Intelligence & Data Science

[GitHub Profile](https://github.com/reubx03) · [Project Repository](https://github.com/reubx03/used-car-price-intelligence)

---

*Developed as a machine learning regression project using Python, Streamlit and AWS EC2.*
