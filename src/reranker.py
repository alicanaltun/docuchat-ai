from typing import List, Optional
from sentence_transformers import CrossEncoder
import streamlit as st
from src.config import DEBUG_MODE

_model_cache = {}

def get_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2")->CrossEncoder:
    model = _model_cache.get(model_name)
    if model is None:
        model = CrossEncoder(model_name_or_path=model_name, max_length=512)
        _model_cache[model_name] = model
    return model

def extract_content(d):
    if hasattr(d, "page_content"):
        return str(d.page_content)
    elif isinstance(d, dict) and "page_content" in d:
        return str(d["page_content"])
    else:
        return str(d)

def rerank(
    query: str,
    documents: List,
    top_n: Optional[int] = None,
    score_threshold: Optional[float] = None,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
) -> List:
    if not documents:
        return []
    
    model = get_reranker(model_name)
    pairs = [(str(query), extract_content(d)) for d in documents]
    scores = model.predict(pairs)
    scored = list(zip(documents, scores))

    if score_threshold is not None:
        scored = [(d, s) for d, s in scored if s >= score_threshold]

    scored.sort(key=lambda x: float(x[1]), reverse=True)

    if top_n is not None:
        scored = scored[:top_n]

    # Streamlit ile skorları yazdır
    if DEBUG_MODE:
        for i, (d, s) in enumerate(scored, start=1):
            st.write(f"Chunk {i} • Skor: {s:.4f}")
            st.write(extract_content(d)[:200] + ("..." if len(extract_content(d)) > 200 else ""))

    ranked = [d for d, _ in scored]
    return ranked
