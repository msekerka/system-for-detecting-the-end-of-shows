import pandas as pd
import os

# Target root directory on the NAS server
NAS_ROOT = "/mnt/nas/sample"


def convert_path(p: str) -> str:
    """
    Converts a local/Windows file path to a format suitable for the NAS server.
    Searches for the anchor point 'sample/' and replaces everything before it with the defined NAS_ROOT.
    """
    # Unify slashes
    p = p.replace("\\", "/")

    marker = "sample/"
    idx = p.lower().find(marker)

    # If the anchor point is not found, returns the original path
    if idx == -1:
        return p

    # Crop the path and append the new root
    relative = p[idx + len(marker):]

    return NAS_ROOT + "/" + relative


def process_csv(input_file: str, output_file: str):
    """
    Loads the specified CSV, applies the convert_path function to all records
    in the 'path' column, and saves the modified dataset to a new file.
    """
    print(f"Processing {input_file}...")

    df = pd.read_csv(input_file)

    # Apply conversion to the entire path column
    df["path"] = df["path"].apply(convert_path)

    # Save without index
    df.to_csv(output_file, index=False)

    print(f"Saved → {output_file}")
    print(f"Example: {df['path'].iloc[0]}")
    print("-" * 50)


def main():
    """
    Main script loop. Iterates through defined files and, if they exist,
    modifies their paths and saves them with the '_fixed' suffix.
    """
    files = ["train.csv", "test.csv"]

    for f in files:
        if os.path.exists(f):
            process_csv(f, f.replace(".csv", "_fixed.csv"))
        else:
            print(f"{f} not found")


if __name__ == "__main__":
    main()