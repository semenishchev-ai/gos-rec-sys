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
        
        index_path = self.cfg["index"]["file_path"]
        self.index = faiss.read_index(index_path)
        self.index.nprobe = self.cfg["index"]["nprobe"]
        
        meta_path = self.cfg["index"]["metadata_path"]
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
            
    def search(self, query: str, k: int = 5):
        query_vector = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1: continue
            item = self.metadata.iloc[idx]
            results.append({
                "rank": i + 1,
                "score": float(distances[0][i]),
                "title": item["title"],
                "authors": item["authors"],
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
