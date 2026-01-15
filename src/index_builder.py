import os
import numpy as np
import faiss
import pickle
from rank_bm25 import BM25Okapi
from data_loader import load_config

def build_index():
    cfg = load_config()
    embeddings_path = cfg["index"]["embeddings_path"]
    index_path = cfg["index"]["file_path"]
    bm25_path = cfg["index"]["bm25_path"] 
    metadata_path = cfg["index"]["metadata_path"]
    
    print(f"Loading embeddings from {embeddings_path}...")
    if not os.path.exists(embeddings_path):
        print("Embeddings file not found. Run embed.py first.")
        return

    embeddings = np.load(embeddings_path)
    d = embeddings.shape[1]
    
    print(f"Building Flat L2 Index (Exact kNN) for {len(embeddings)} vectors (dim={d})...")
    index = faiss.IndexFlatL2(d)
    
    if embeddings.dtype != "float32":
        embeddings = embeddings.astype("float32")
        
    print("Adding embeddings to index...")
    index.add(embeddings)
    
    print(f"Saving index to {index_path}...")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    
    print("Building BM25 Index for Hybrid Search...")
    with open(metadata_path, "rb") as f:
        df = pickle.load(f)
    corpus = (df["title"].astype(str) + " " + df["authors"].astype(str)).apply(lambda x: x.lower().split()).tolist()
    
    bm25 = BM25Okapi(corpus)
    
    print(f"Saving BM25 index to {bm25_path}...")
    os.makedirs(os.path.dirname(bm25_path), exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
        
    print("Index build complete (FAISS + BM25).")

if __name__ == "__main__":
    build_index()
