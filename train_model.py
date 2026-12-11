
import pandas as pd
import pickle

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_FILE = PROJECT_ROOT / "data" / "defects.csv"
MODEL_FILE = PROJECT_ROOT / "defect_model.pkl"


# Step 1: Load dataset
data = pd.read_csv(DATA_FILE)

print("Defect Dataset:")
print(data)


# Step 2: Separate features and labels
X = data[["component", "application_crash", "users_affected"]]

y = data["severity"]
print(X)
print(y)

# Step 3: Identify categorical and numerical features
categorical_features = ["component"]

numerical_features = [
    "application_crash",
    "users_affected"
]


# Step 4: Convert categorical features into numbers
preprocessor = ColumnTransformer(
    transformers=[
        (
            "component_encoder",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# Step 5: Create ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]
)


# Step 6: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


# Step 7: Train model
model.fit(X_train, y_train)

print("\nModel training completed!")


# Step 8: Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# Step 9: Save trained model
with open(MODEL_FILE, "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
