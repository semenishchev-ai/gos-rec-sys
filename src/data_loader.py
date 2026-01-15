import os
import yaml
import pandas as pd
import requests
from typing import Dict, Any

def load_config(config_path: str = "config/config.yml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def download_data(config: Dict[str, Any]) -> None:
    url = config["data"]["dataset_url"]
    output_path = config["data"]["raw_path"]
    
    if os.path.exists(output_path):
        print(f"Data already exists at {output_path}")
        return

    print(f"Downloading data from {url}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    response = requests.get(url)
    response.raise_for_status()
    
    with open(output_path, "wb") as f:
        f.write(response.content)
    print("Download complete.")

def load_and_process_data(config: Dict[str, Any]) -> pd.DataFrame:
    raw_path = config["data"]["raw_path"]
    
    if not os.path.exists(raw_path):
        download_data(config)
    
    print(f"Loading data from {raw_path}...")
    try:
        df = pd.read_csv(raw_path, on_bad_lines='skip')
    except Exception as e:
        print(f"Error reading CSV: {e}")
        raise

    print(f"Columns found: {df.columns.tolist()}")
    
    column_map = {
        'author': 'authors',
        'coverImg': 'image',
        'rating': 'average_rating'
    }
    df = df.rename(columns=column_map)
    
    if 'authors' not in df.columns and 'author' in df.columns:
        df = df.rename(columns={'author': 'authors'})
        
    required_cols = ['title', 'authors', 'description']
    for col in required_cols:
        if col not in df.columns:
            for existing_col in df.columns:
                if existing_col.lower() == col:
                    df = df.rename(columns={existing_col: col})
                    break
            else:
                print(f"Warning: Column '{col}' not found. Creating empty.")
                df[col] = ""

    df = df.fillna("")
    
    df["text_to_embed"] = (
        "Title: " + df["title"].astype(str) + ". " +
        "Author: " + df["authors"].astype(str) + ". " +
        "Description: " + df["description"].astype(str)
    )
    
    if 'image' not in df.columns:
        df['image'] = ""
        
    print(f"Loaded and processed {len(df)} records.")
    
    output_path = config["data"]["processed_path"]
    df.to_pickle(output_path)
    print(f"Saved processed data to {output_path}")
    
    return df

if __name__ == "__main__":
    cfg = load_config()
    df = load_and_process_data(cfg)
    print(df.head()[["title", "text_to_embed"]])
