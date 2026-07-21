import argparse
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
TARGET_COLUMN = "dropout_label"


def load_raw_dataset(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {input_path}")
    df = pd.read_csv(input_path, sep=";")
    df.columns = [column.strip() for column in df.columns]
    return df


def preprocess_student_dropout(raw_df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(FEATURE_COLUMNS + ["Target"]) - set(raw_df.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}")

    df = raw_df.copy()
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=FEATURE_COLUMNS + ["Target"]).reset_index(drop=True)

    processed = df[FEATURE_COLUMNS].astype(float).copy()
    processed[TARGET_COLUMN] = (df["Target"] == "Dropout").astype(int)

    scaler = StandardScaler()
    processed[FEATURE_COLUMNS] = scaler.fit_transform(processed[FEATURE_COLUMNS])
    return processed


def save_preprocessed_dataset(processed_df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "students_dropout_preprocessed.csv"
    processed_df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess UCI Predict Students' Dropout dataset.")
    parser.add_argument("--input", required=True, help="Path ke data.csv raw.")
    parser.add_argument("--output", required=True, help="Folder output dataset preprocessing.")
    args = parser.parse_args()

    raw_df = load_raw_dataset(args.input)
    processed_df = preprocess_student_dropout(raw_df)
    output_path = save_preprocessed_dataset(processed_df, args.output)
    print(f"Dataset preprocessing tersimpan di {output_path}")
    print(f"Shape: {processed_df.shape}")
    print(f"Distribusi target: {processed_df[TARGET_COLUMN].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
