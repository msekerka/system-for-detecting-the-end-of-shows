import json
import pandas as pd

# Fixed paths to input files
SAMPLES_CSV = r"samples.csv"
SPLITS_JSON = r"splits.json"

def load_samples_csv(path: str) -> pd.DataFrame:
    """
    Loads samples from a CSV file and performs basic data validation 
    (checks for the presence of mandatory columns and uniqueness of IDs).
    """
    df = pd.read_csv(path)
    required = {"id", "path", "label"}
    
    # Check for missing columns
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"samples CSV missing columns: {missing}")
        
    # Check for duplicate IDs
    if df["id"].duplicated().any():
        raise ValueError("samples CSV has duplicated ids")
        
    return df

def load_splits(path: str) -> dict:
    """
    Loads the dataset split (train/test) from a JSON file and validates
    its format.
    """
    with open(path, "r", encoding="utf-8") as f:
        splits = json.load(f)
        
    # Verify that JSON contains the correct keys and lists
    for k in ("train", "test"):
        if k not in splits:
            raise ValueError(f"splits missing key: {k}")
        if not isinstance(splits[k], list):
            raise ValueError(f"splits[{k}] is not a list")
            
    return splits

def make_split(df: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    """
    Filters the DataFrame to only those rows whose ID is present 
    in the provided list (for creating the test/train set).
    """
    ids_set = set(ids)
    out = df[df["id"].isin(ids_set)].copy()
    
    # Detect missing IDs that are in the split but not in the CSV
    if len(out) != len(ids_set):
        present = set(out["id"].tolist())
        missing = sorted(list(ids_set - present))[:20]
        raise ValueError(f"Some ids from split not found in samples, e.g.: {missing}")
        
    return out

def summarize(df: pd.DataFrame, name: str) -> None:
    """
    Prints basic statistics about the created split to the console 
    (total number of samples and distribution of individual classes/labels).
    """
    counts = df["label"].value_counts(dropna=False).to_dict()
    print(f"{name}: {len(df)} samples | label counts: {counts}")

def main():
    """
    Main script pipeline: Loads input data, performs splitting 
    according to the JSON definition, prints statistics, and generates output CSVs.
    """
    samples = load_samples_csv(SAMPLES_CSV)
    splits = load_splits(SPLITS_JSON)

    # Create training and testing sets
    train_df = make_split(samples, splits["train"])
    test_df  = make_split(samples, splits["test"])

    # Print statistics
    summarize(train_df, "train")
    summarize(test_df, "test")

    # Trim to only the required columns
    train_pairs = train_df[["id", "path", "label"]]
    test_pairs  = test_df[["id", "path", "label"]]

    # Save the resulting splits
    train_pairs.to_csv("train.csv", index=False)
    test_pairs.to_csv("test.csv", index=False)

    print("Saved: train.csv, test.csv")

if __name__ == "__main__":
    main()