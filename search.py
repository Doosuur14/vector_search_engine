import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load the constructed index
index = faiss.read_index("index/faiss_index.faiss")
with open("index/documents.pkl", "rb") as f:
    documents = pickle.load(f)

model = SentenceTransformer('all-MiniLM-L6-v2')

def semantic_search(query: str, top_k: int = 5):
    # Convert query to vector
    query_vec = model.encode([query], normalize_embeddings=True).astype('float32')
    
    # Search in the constructed index
    distances, indices = index.search(query_vec, top_k)
    
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "rank": i+1,
            "score": float(distances[0][i]),
            "text": documents[idx]
        })
    return results

# Test
if __name__ == "__main__":
    query = input("Введите ваш поисковый запрос: ") or "Как работает векторный поиск?"
    results = semantic_search(query)
    
    print(f"\nРезультаты поиска для: '{query}'\n")
    for r in results:
        print(f"{r['rank']}. Score: {r['score']:.4f}")
        print(f"   {r['text'][:200]}...\n")