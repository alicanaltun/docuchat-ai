from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List, Union

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_embedder():
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)

def embed_text(text: str) -> List[float]:
    embedder = get_embedder()
    return embedder.embed_query(text)

def embed_texts(texts: List[str]) -> List[List[float]]:
    embedder = get_embedder()
    return embedder.embed_documents(texts)