import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from data_loader import load_config, load_and_process_data

def generate_embeddings():
    cfg = load_config()
    df = load_and_process_data(cfg)
    
    model_name = cfg["model_name"]
    device = cfg["device"]
    
    print(f"Loading model {model_name} on {device}...")
    model = SentenceTransformer(model_name, device=device)
    
    texts = df["text_to_embed"].tolist()
    print(f"Generating embeddings for {len(texts)} items...")
    
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)
    
    os.makedirs(os.path.dirname(cfg["index"]["embeddings_path"]), exist_ok=True)
    
    print(f"Saving embeddings to {cfg['index']['embeddings_path']}...")
    np.save(cfg["index"]["embeddings_path"], embeddings)
    
    print(f"Saving metadata to {cfg['index']['metadata_path']}...")
    with open(cfg["index"]["metadata_path"], "wb") as f:
        pickle.dump(df, f)
        
    print("Embedding generation complete.")

if __name__ == "__main__":
    generate_embeddings()
