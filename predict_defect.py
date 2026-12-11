
import pickle
from pathlib import Path
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_FILE = PROJECT_ROOT / "defect_model.pkl"


# Step 1: Load the trained model
with open(MODEL_FILE, "rb") as file:
    model = pickle.load(file)


# Step 2: Define a new defect
new_defect = pd.DataFrame([
    {
        "component": "Search",
        "application_crash": 0,
        "users_affected": 20
    }
])


# Step 3: Predict defect severity
prediction = model.predict(new_defect)


# Step 4: Display prediction
print("New Defect Details:")
print(new_defect)

print("\nPredicted Defect Severity:", prediction[0])
