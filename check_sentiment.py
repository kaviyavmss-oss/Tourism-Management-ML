
import joblib
import pandas as pd
from pathlib import Path

# =====================================================
# 1. FILE PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "sentiment"
    / "Tourism_KNN_Sentiment_Model.pkl"
)

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "sentiment"
    / "TripAdvisor_Sentiment_Preprocessed.csv"
)


# =====================================================
# 2. CHECK FILES
# =====================================================

print("=" * 60)
print("TOURISM SENTIMENT MODEL INSPECTION")
print("=" * 60)

print("\nChecking model file...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model file found successfully!")

print("\nChecking dataset file...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

print("Dataset file found successfully!")


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

print("\nLoading trained sentiment model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

print("\nModel type:")
print(type(model))


# =====================================================
# 4. INSPECT MODEL STRUCTURE
# =====================================================

print("\n" + "=" * 60)
print("MODEL DETAILS")
print("=" * 60)

print("\nModel representation:")
print(model)

if hasattr(model, "steps"):

    print("\nPipeline steps:")

    for step_name, step_object in model.steps:

        print(
            f"{step_name}: {type(step_object)}"
        )

if hasattr(model, "named_steps"):

    print("\nNamed pipeline steps:")

    for name, component in model.named_steps.items():

        print(name, ":", type(component))

if hasattr(model, "classes_"):

    print("\nModel classes:")
    print(model.classes_)

if hasattr(model, "n_neighbors"):

    print("\nNumber of neighbours:")
    print(model.n_neighbors)


# =====================================================
# 5. LOAD PREPROCESSED DATASET
# =====================================================

print("\n" + "=" * 60)
print("SENTIMENT DATASET DETAILS")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:")
print(df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# =====================================================
# 6. SENTIMENT DISTRIBUTION
# =====================================================

if "Sentiment" in df.columns:

    print("\nSentiment distribution:")
    print(df["Sentiment"].value_counts())

    print("\nSentiment percentages:")
    print(
        df["Sentiment"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


# =====================================================
# 7. SAMPLE REVIEW
# =====================================================

if "Review" in df.columns:

    print("\nSample review:")
    print(df["Review"].iloc[0])


# =====================================================
# 8. FINAL INSPECTION
# =====================================================

print("\n" + "=" * 60)
print("MODEL INSPECTION COMPLETED")
print("=" * 60)
