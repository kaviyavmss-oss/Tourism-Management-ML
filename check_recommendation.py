
import joblib
import pandas as pd

from pathlib import Path


# ==================================================
# 1. PROJECT LOCATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

print("=" * 65)
print("TOURISM RECOMMENDATION FILE INSPECTION")
print("=" * 65)


# ==================================================
# 2. FILES TO CHECK
# ==================================================

required_files = [

    "Tourism_Recommendation_Model.pkl",

    "Tourism_Recommendation_Location_Corrected.csv",

    "Corrected_Attraction_Details.csv",

    "Attraction_Statistics.csv",

    "Attraction_Similarity_Matrix.csv",

    "Tourism_Recommendations.csv"

]


found_files = {}


for filename in required_files:

    matches = list(BASE_DIR.rglob(filename))

    if matches:

        found_files[filename] = matches[0]

        print("\nFOUND:", filename)

        print("LOCATION:", matches[0])

    else:

        print("\nNOT FOUND:", filename)


# ==================================================
# 3. INSPECT CSV FILES
# ==================================================

print("\n")
print("=" * 65)
print("CSV DATASET INSPECTION")
print("=" * 65)


for filename, filepath in found_files.items():

    if filepath.suffix.lower() != ".csv":
        continue

    print("\n" + "-" * 65)

    print("FILE:", filename)

    try:

        df = pd.read_csv(filepath)

        print("Shape:", df.shape)

        print("\nColumns:")

        print(df.columns.tolist())

        print("\nFirst 3 rows:")

        print(df.head(3).to_string(index=False))

    except Exception as error:

        print("CSV ERROR:", error)


# ==================================================
# 4. INSPECT SAVED MODEL
# ==================================================

print("\n")
print("=" * 65)
print("SAVED RECOMMENDATION MODEL INSPECTION")
print("=" * 65)


model_name = "Tourism_Recommendation_Model.pkl"


if model_name in found_files:

    model_path = found_files[model_name]

    try:

        model = joblib.load(model_path)

        print("\nModel loaded successfully.")

        print("Main object type:", type(model))

        if isinstance(model, dict):

            print("\nModel dictionary keys:")

            for key, value in model.items():

                print("\nKey:", key)

                print("Object type:", type(value))

                if isinstance(value, pd.DataFrame):

                    print("Shape:", value.shape)

                    print("Columns:", value.columns.tolist())

                elif hasattr(value, "shape"):

                    print("Shape:", value.shape)

                elif isinstance(value, (list, tuple, set)):

                    print("Number of items:", len(value))

                elif isinstance(value, dict):

                    print("Nested dictionary keys:")

                    print(list(value.keys())[:30])

                elif isinstance(value, (str, int, float, bool)):

                    print("Value:", value)

        elif isinstance(model, pd.DataFrame):

            print("Shape:", model.shape)

            print("Columns:", model.columns.tolist())

        elif hasattr(model, "get_params"):

            print("\nModel parameters:")

            print(model.get_params())

        else:

            print("Model details:", model)

    except Exception as error:

        print("\nMODEL LOADING ERROR:")

        print(error)

else:

    print("\nRecommendation model file was not found.")


# ==================================================
# 5. FINAL SUMMARY
# ==================================================

print("\n")
print("=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)

print(
    "Files found:",
    len(found_files),
    "out of",
    len(required_files)
)
