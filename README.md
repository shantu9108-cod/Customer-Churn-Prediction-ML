# Customer Churn Prediction Using Machine Learning

A beginner-friendly data science project that explores customer churn and trains a machine learning classification model to predict whether a customer may leave a service.

## Project files

- `customer_churn.csv` – small synthetic sample dataset for learning.
- `data_analysis.ipynb` – exploratory data analysis notebook.
- `train_model.py` – preprocessing, model training, and evaluation.
- `visualization.py` – creates charts.
- `requirements.txt` – required Python libraries.

## Important data note

The included CSV is synthetic sample data, not real customer information. It is very small and should not be used to draw business conclusions or claim production-level model performance.

For a realistic extension, download the IBM Telco Customer Churn dataset from:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Check the dataset's current licence and terms before reuse or redistribution. If you use it, save it as `customer_churn.csv` in this folder. The training script expects a `Churn` column with Yes/No values.

## Setup on Windows

You need Python 3.9 or newer. Open Command Prompt in this folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the project

Train and evaluate the model:

```bash
python train_model.py
```

Generate charts:

```bash
python visualization.py
```

Open the analysis notebook:

```bash
jupyter notebook data_analysis.ipynb
```

The model prints evaluation metrics when you run it. No accuracy score is claimed in advance; results depend on the dataset and split.

## What you will learn

1. Load and inspect data with Pandas.
2. Explore churn and customer features.
3. Handle missing values and encode categorical columns.
4. Split data into training and test sets.
5. Train a Random Forest classifier.
6. Evaluate predictions using accuracy, a classification report, and a confusion matrix.
7. Create charts with Matplotlib.

## Future improvements

- Use a larger, properly licensed dataset.
- Add cross-validation and feature importance.
- Compare Logistic Regression, Decision Tree, and Random Forest.
- Build a Power BI dashboard or Streamlit app.

## Author

Shantalingayya Mathapathi
