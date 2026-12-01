
import joblib
from pathlib import Path
import pandas as pd


# =====================================================
# 1. LOAD MODEL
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

model = joblib.load(MODEL_PATH)

data = pd.read_csv(DATASET_PATH)

preprocessor = model.named_steps["preprocessor"]


# =====================================================
# 2. DISPLAY TRANSFORMER INFORMATION
# =====================================================

print("=" * 65)
print("HOTEL PREPROCESSING PIPELINE INSPECTION")
print("=" * 65)

print("\nTransformer Details:")

for name, transformer, columns in preprocessor.transformers_:

    print("\nTransformer:", name)

    print("Transformer Type:", type(transformer).__name__)

    print("Columns:")

    print(list(columns))

    print("Transformer Details:")

    print(transformer)


# =====================================================
# 3. CATEGORICAL ENCODING INFORMATION
# =====================================================

print("\n" + "=" * 65)
print("CATEGORICAL ENCODING INFORMATION")
print("=" * 65)

for name, transformer, columns in preprocessor.transformers_:

    if hasattr(transformer, "categories_"):

        print("\nTransformer:", name)

        for column, categories in zip(
            columns,
            transformer.categories_
        ):

            print(f"\n{column}:")

            print(list(categories))


# =====================================================
# 4. NUMERICAL FEATURE RANGES
# =====================================================

print("\n" + "=" * 65)
print("NUMERICAL FEATURE RANGES")
print("=" * 65)

numeric_columns = [
    column
    for name, transformer, columns in preprocessor.transformers_
    if name != "remainder"
    and data[columns].select_dtypes(include="number").shape[1]
       == len(columns)
    for column in columns
]

if numeric_columns:

    print(
        data[numeric_columns]
        .describe()
        .round(2)
        .to_string()
    )


# =====================================================
# 5. TARGET INFORMATION
# =====================================================

print("\n" + "=" * 65)
print("TARGET CLASS INFORMATION")
print("=" * 65)

print("Model classes:", model.classes_)

print("\n" + "=" * 65)
print("PREPROCESSOR INSPECTION COMPLETED")
print("=" * 65)
