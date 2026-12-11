# Defect Severity Classification using Machine Learning

## Project Overview

This project demonstrates a basic supervised Machine Learning classification workflow using software defect data.

A Decision Tree Classifier is trained to predict defect severity based on defect characteristics.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Pytest
- Pickle
- Git and GitHub

## Project Structure

```text
Week5-Defect-Classification/
├── data/
│   └── defects.csv
├── train_model.py
├── predict_defect.py
├── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Features

- Loads defect data from a CSV file.
- Separates input features and target labels.
- Converts categorical data using One-Hot Encoding.
- Splits data into training and testing sets.
- Trains a Decision Tree Classifier.
- Evaluates the model using classification metrics.
- Saves and reloads the trained model.
- Predicts the severity of new defects.
- Performs basic functional testing using Pytest.

## Setup

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Train the model:

```bash
python train_model.py
```

Predict defect severity:

```bash
python predict_defect.py
```

Run functional tests:

```bash
python -m pytest test_model.py -v
```

## Important Note

This project uses a small synthetic dataset for educational purposes. Its predictions and evaluation metrics are not suitable for real-world defect prioritization.

## Learning Outcomes

- Understanding supervised Machine Learning.
- Working with features and labels.
- Understanding model training and inference.
- Learning basic model evaluation.
- Applying functional testing to an ML model.