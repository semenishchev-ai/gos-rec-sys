import os
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
import faiss
import argparse
from data_loader import load_config

class BookSearcher:
    def __init__(self):
        self.cfg = load_config()
        self._load_resources()
        
    def _load_resources(self):
        print("Loading resources...")
        self.model = SentenceTransformer(self.cfg["model_name"], device=self.cfg["device"])
        
        # Load FAISS
        index_path = self.cfg["index"]["file_path"]
        self.index = faiss.read_index(index_path)
        
        # Load BM25
        bm25_path = self.cfg.get("index", {}).get("bm25_path", "data/bm25.pkl")
        if os.path.exists(bm25_path):
            with open(bm25_path, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            print("Warning: BM25 index not found. Keyword search will be disabled.")
            self.bm25 = None
        
        meta_path = self.cfg["index"]["metadata_path"]
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
            
    def _search_semantic(self, query: str, k: int):
        query_vector = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1: continue
            results.append((idx, float(distances[0][i])))
        return results

    def _search_keyword(self, query: str, k: int):
        if not self.bm25:
            return []
        
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_n = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_n:
            if scores[idx] > 0:
                results.append((idx, scores[idx]))
        return results

    def search(self, query: str, k: int = 10):
        k_sem = k // 2
        k_kw = k - k_sem
        
        sem_results = self._search_semantic(query, k_sem)
        kw_results = self._search_keyword(query, k_kw)
        
        final_indices = []
        seen_ids = set()
        
        max_len = max(len(sem_results), len(kw_results))
        for i in range(max_len):
            if i < len(sem_results):
                idx, score = sem_results[i]
                if idx not in seen_ids:
                    final_indices.append((idx, score, "Semantic"))
                    seen_ids.add(idx)
            if i < len(kw_results):
                idx, score = kw_results[i]
                if idx not in seen_ids:
                    final_indices.append((idx, score, "Keyword"))
                    seen_ids.add(idx)
        
        results = []
        for rank, (idx, score, source) in enumerate(final_indices[:k]):
            item = self.metadata.iloc[idx]
            results.append({
                "rank": rank + 1,
                "score": score,
                "source": source,
                "title": item["title"],
                "authors": item["authors"],
                "description": item.get("description", "No description available."),
                "image": item.get("image", ""),
                "rating": item.get("average_rating", "N/A"),
                "id":  item.get("id", idx)
            })
        return results

def main():
    parser = argparse.ArgumentParser(description="Book Recommendation Search")
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("--k", type=int, default=5, help="Number of results")
    args = parser.parse_args()

    searcher = BookSearcher()
    
    if args.query:
        results = searcher.search(args.query, args.k)
        print(f"Results for '{args.query}':")
        for res in results:
            print(f"{res['rank']}. {res['title']} by {res['authors']} (Dist: {res['score']:.4f})")
    else:
        print("Entering interactive mode. Type 'exit' to quit.")
        while True:
            query = input("Query: ")
            if query.lower() in ["exit", "quit"]:
                break
            results = searcher.search(query, args.k)
            for res in results:
                print(f"{res['rank']}. {res['title']} by {res['authors']} (Dist: {res['score']:.4f})")

if __name__ == "__main__":
    main()
