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
    df = pd.read_csv(raw_path)
    
    df = df.fillna("")
    
    df["text_to_embed"] = (
        "Title: " + df["title"] + ". " +
        "Authors: " + df["authors"] + "."
    )
    
    print(f"Loaded {len(df)} records.")
    return df

if __name__ == "__main__":
    cfg = load_config()
    df = load_and_process_data(cfg)
    print(df.head()[["title", "text_to_embed"]])
