import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os

# 1. Load or create your documents
# Example: you can put your texts in a CSV or list
documents = [
    "Машинное обучение позволяет компьютерам учиться без явного программирования.",
    "Векторный поиск находит документы по смыслу, а не только по ключевым словам.",
    "FAISS — это библиотека для быстрого поиска по большим наборам векторов.",
    "Sentence Transformers создают качественные эмбеддинги для текста.",
    # Add 50–500 of your own texts here (or load from CSV)
]

# If you have a CSV file:
# df = pd.read_csv("data/documents.csv")
# documents = df['text'].tolist()

print(f"Загружено {len(documents)} документов.")

# 2. Create embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')   # fast and good model
embeddings = model.encode(documents, normalize_embeddings=True).astype('float32')

print(f"Эмбеддинги созданы. Размер: {embeddings.shape}")

# 3. Build FAISS index (this is the "построенный индекс")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)   # Inner Product = cosine similarity after normalization
index.add(embeddings)

print(f"FAISS индекс построен. Количество векторов: {index.ntotal}")

# 4. Save everything
os.makedirs("index", exist_ok=True)
faiss.write_index(index, "index/faiss_index.faiss")

with open("index/documents.pkl", "wb") as f:
    pickle.dump(documents, f)

print("Индекс успешно сохранён в папку 'index/'")