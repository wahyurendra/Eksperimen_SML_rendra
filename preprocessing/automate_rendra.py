import argparse
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TARGET_COLUMN = "quality_label"


def load_raw_dataset(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {input_path}")
    return pd.read_csv(input_path, sep=";")


def preprocess_wine_quality(raw_df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(FEATURE_COLUMNS + ["quality"]) - set(raw_df.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}")

    df = raw_df.copy()
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=FEATURE_COLUMNS + ["quality"]).reset_index(drop=True)

    processed = df[FEATURE_COLUMNS].astype(float).copy()
    processed[TARGET_COLUMN] = (df["quality"].astype(int) >= 6).astype(int)

    scaler = StandardScaler()
    processed[FEATURE_COLUMNS] = scaler.fit_transform(processed[FEATURE_COLUMNS])
    return processed


def save_preprocessed_dataset(processed_df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "winequality_preprocessed.csv"
    processed_df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess UCI Wine Quality Red dataset.")
    parser.add_argument("--input", required=True, help="Path ke winequality-red.csv raw.")
    parser.add_argument("--output", required=True, help="Folder output dataset preprocessing.")
    args = parser.parse_args()

    raw_df = load_raw_dataset(args.input)
    processed_df = preprocess_wine_quality(raw_df)
    output_path = save_preprocessed_dataset(processed_df, args.output)
    print(f"Dataset preprocessing tersimpan di {output_path}")
    print(f"Shape: {processed_df.shape}")
    print(f"Distribusi target: {processed_df[TARGET_COLUMN].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
