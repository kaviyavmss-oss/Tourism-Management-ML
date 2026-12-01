
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "chatbot" /
    "KNN_Travel_Chatbot_Model.pkl"
)

DATASET_PATH = (
    BASE_DIR / "datasets" / "chatbot" /
    "Travel_Chatbot_Preprocessed.csv"
)

print("=" * 60)
print("CHATBOT MODEL INSPECTION")
print("=" * 60)

# Load saved model
model = joblib.load(MODEL_PATH)

print("\nModel type:")
print(type(model))

if isinstance(model, dict):

    print("\nModel dictionary keys:")

    for key, value in model.items():

        print(f"\nKey: {key}")
        print("Type:", type(value))

        if hasattr(value, "shape"):
            print("Shape:", value.shape)

        if hasattr(value, "steps"):
            print("Pipeline steps:", value.steps)

        if hasattr(value, "classes_"):
            print("Classes:", value.classes_)

else:

    if hasattr(model, "steps"):
        print("\nPipeline steps:")
        print(model.steps)

    if hasattr(model, "classes_"):
        print("\nModel classes:")
        print(model.classes_)

# Inspect dataset
print("\n" + "=" * 60)
print("CHATBOT DATASET INSPECTION")
print("=" * 60)

data = pd.read_csv(DATASET_PATH)

print("\nDataset shape:")
print(data.shape)

print("\nDataset columns:")
print(data.columns.tolist())

print("\nFirst five records:")
print(data.head().to_string(index=False))

print("\nMissing values:")
print(data.isnull().sum())

print("\nCHATBOT MODEL INSPECTION COMPLETED")
