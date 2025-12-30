import os
import numpy as np
import faiss
from data_loader import load_config

def build_index():
    cfg = load_config()
    embeddings_path = cfg["index"]["embeddings_path"]
    index_path = cfg["index"]["file_path"]
    
    print(f"Loading embeddings from {embeddings_path}...")
    if not os.path.exists(embeddings_path):
        print("Embeddings file not found. Run embed.py first.")
        return

    embeddings = np.load(embeddings_path)
    d = embeddings.shape[1]
    
    nlist = cfg["index"]["nlist"]
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    
    print(f"Training FAISS index (dim={d}, nlist={nlist})...")
    if embeddings.dtype != "float32":
        embeddings = embeddings.astype("float32")
        
    index.train(embeddings)
    
    print("Adding embeddings to index...")
    index.add(embeddings)
    
    print(f"Saving index to {index_path}...")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    print("Index build complete.")

if __name__ == "__main__":
    build_index()
