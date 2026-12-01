
import joblib
import pandas as pd
from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "hotel" /
    "KNN_Hotel_Booking_Model.pkl"
)

DATASET_PATH = (
    BASE_DIR / "datasets" / "hotel" /
    "Hotel_Booking_Preprocessed.csv"
)


# =====================================================
# 2. CHECK FILES
# =====================================================

print("=" * 65)
print("HOTEL BOOKING MODEL INSPECTION")
print("=" * 65)

print("\nChecking required files...")

print("Model exists:", MODEL_PATH.exists())
print("Dataset exists:", DATASET_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)


# =====================================================
# 3. LOAD MODEL
# =====================================================

print("\n" + "=" * 65)
print("MODEL INFORMATION")
print("=" * 65)

model = joblib.load(MODEL_PATH)

print("Model type:", type(model).__name__)

print("Number of input features:",
      getattr(model, "n_features_in_", "Not available"))

print("Model classes:",
      getattr(model, "classes_", "Not available"))

if hasattr(model, "named_steps"):

    print("\nPipeline steps:")

    for name, step in model.named_steps.items():

        print(name, ":", type(step).__name__)

        if hasattr(step, "n_neighbors"):
            print("Number of neighbours:", step.n_neighbors)

    print("\nFeature names:")

    if hasattr(model, "feature_names_in_"):
        print(list(model.feature_names_in_))

else:

    print("\nModel is not a Pipeline.")


# =====================================================
# 4. LOAD HOTEL DATASET
# =====================================================

print("\n" + "=" * 65)
print("HOTEL DATASET INFORMATION")
print("=" * 65)

data = pd.read_csv(DATASET_PATH)

print("Dataset shape:", data.shape)

print("\nColumn names:")

for column in data.columns:
    print(column)


# =====================================================
# 5. DATA TYPES
# =====================================================

print("\n" + "=" * 65)
print("COLUMN DATA TYPES")
print("=" * 65)

print(data.dtypes.to_string())


# =====================================================
# 6. MISSING VALUES
# =====================================================

print("\n" + "=" * 65)
print("MISSING VALUE CHECK")
print("=" * 65)

print(data.isnull().sum().to_string())


# =====================================================
# 7. TARGET COLUMN INSPECTION
# =====================================================

print("\n" + "=" * 65)
print("POSSIBLE TARGET COLUMN")
print("=" * 65)

if "is_canceled" in data.columns:

    print(data["is_canceled"].value_counts())

    print("\nCancellation distribution (%):")

    print(
        data["is_canceled"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

else:

    print("Column 'is_canceled' not found.")

    print("Please inspect the column list above.")


# =====================================================
# 8. SAMPLE RECORDS
# =====================================================

print("\n" + "=" * 65)
print("FIRST FIVE DATASET RECORDS")
print("=" * 65)

print(data.head().to_string(index=False))


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("HOTEL MODEL INSPECTION COMPLETED")
print("=" * 65)
