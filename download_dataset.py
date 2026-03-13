import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def download_uci_dataset(dataset_name, target_column=None):
    """
    Download dataset from OpenML (UCI repository)
    Available datasets: 'mushroom', 'spambase', 'adult', 'credit-g', 'banknote-authentication'
    """
    print(f"Downloading {dataset_name} dataset...")

    try:
        # Fetch dataset from OpenML
        data = fetch_openml(name=dataset_name, version=1, as_frame=True)
        df = data.frame

        print(f"Dataset shape: {df.shape}")
        print(f"Features: {len(df.columns) - 1}")  # Excluding target

        # Handle categorical features
        for col in df.select_dtypes(include=['object', 'category']):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

        # Handle missing values
        df = df.dropna()

        # If target column not specified, assume last column
        if target_column is None:
            target_column = df.columns[-1]

        X = df.drop(target_column, axis=1)
        y = df[target_column]

        # Convert target to numeric if needed
        if y.dtype == 'object':
            le = LabelEncoder()
            y = le.fit_transform(y)

        print(f"Final dataset shape: {X.shape}")
        print(f"Target classes: {len(np.unique(y))}")

        return X, y

    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None, None

# Download a dataset with many features
if __name__ == "__main__":
    # Options for datasets with 100+ features:
    # 'mushroom' (22 features), 'spambase' (57 features), 'adult' (14 features - too small)
    # 'isolet' (617 features), 'har' (561 features), 'mnist' (784 features)

    datasets = {
        'isolet': 'isolet',  # Isolated Letter Speech Recognition - 617 features
        'har': 'har',       # Human Activity Recognition - 561 features
        'mushroom': 'mushroom',  # Mushroom classification - 22 features (backup)
        'spambase': 'spambase'   # Spam email classification - 57 features (backup)
    }

    # Try to download a large dataset first
    for name, openml_name in datasets.items():
        X, y = download_uci_dataset(openml_name)
        if X is not None and X.shape[1] >= 100:
            print(f"Successfully downloaded {name} dataset with {X.shape[1]} features!")

            # Save to CSV
            df_combined = X.copy()
            df_combined['target'] = y
            df_combined.to_csv(f'data/{name}_dataset.csv', index=False)
            print(f"Saved to data/{name}_dataset.csv")
            break
        elif X is not None:
            print(f"{name} has only {X.shape[1]} features, trying next dataset...")
    else:
        print("Could not find a suitable dataset with 100+ features. Using backup dataset.")
        # Fallback to a smaller dataset if needed
        X, y = download_uci_dataset('spambase')
        if X is not None:
            df_combined = X.copy()
            df_combined['target'] = y
            df_combined.to_csv('data/spambase_dataset.csv', index=False)
            print("Saved spambase dataset (57 features) as fallback")