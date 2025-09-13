# src/evaluation.py
import os
import json
import pandas as pd
from typing import List
from datetime import datetime
from sentence_transformers import SentenceTransformer
from ragas.embeddings import BaseRagasEmbeddings
from ragas.evaluation import evaluate
from ragas.metrics import context_precision, answer_relevancy, faithfulness
from ragas.dataset_schema import EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from langchain.chat_models import ChatOpenAI
import streamlit as st
import tiktoken
from src.query_handler import rag_answer
from src.query_translator import generate_sub_queries
from collections import deque
import time
from src.utils import _build_eval_path

# Rate limiter sınıfı
class TokenRateLimiter:
    def __init__(self, limit_per_minute: int):
        self.limit = limit_per_minute
        self.history = deque()  # (timestamp, tokens)

    def wait(self, tokens: int):
        now = time.time()
        # 60 saniyeden eski tokenları temizle
        while self.history and now - self.history[0][0] > 60:
            self.history.popleft()

        total_tokens_last_minute = sum(t[1] for t in self.history)
        print(f"[RateLimiter] Mevcut token: {tokens}, Son 60s token: {total_tokens_last_minute}, Limit: {self.limit}")

        if total_tokens_last_minute + tokens > self.limit:
            sleep_time = 60 - (now - self.history[0][0])
            if sleep_time > 0:
                print(f"[RateLimiter] Token limiti aşıldı, {sleep_time:.1f}s bekleniyor...")
                time.sleep(sleep_time)

        self.history.append((time.time(), tokens))

# Token Sayacı 
def count_tokens(text: str, model_name: str):
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text or ""))

# Run Evaluation
rate_limiters = {
    "llama3-70b-8192": TokenRateLimiter(6000),
    "Meta-Llama-3.3-70B-Instruct": TokenRateLimiter(6000)
}
# ---------------- Embeddings ----------------
class MiniLMEmbeddings(BaseRagasEmbeddings):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return self.model.encode(documents, convert_to_tensor=True).cpu().numpy().tolist()

    async def aembed_documents(self, documents: List[str]) -> List[List[float]]:
        return self.embed_documents(documents)

    def embed_query(self, query: str) -> List[float]:
        return self.model.encode([query], convert_to_tensor=True).cpu().numpy()[0].tolist()

    async def aembed_query(self, query: str) -> List[float]:
        return self.embed_query(query)


# ---------------- Helper ----------------
def collect_streaming_response(stream) -> str:
    texts = []
    for chunk in stream:
        texts.append(getattr(chunk, "content", str(chunk)))
    return "".join(texts)


# ---------------- Save Eval ----------------
def save_eval_to_json(eval_df, scores, params, user_id):
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(BASE_DIR, "eval_exports")
    os.makedirs(output_dir, exist_ok=True)

    question = params.get("query", "default")
    file_path = _build_eval_path(user_id, question, base_dir=output_dir)

    # DataFrame → dict listesi
    eval_df_records = eval_df.to_dict(orient="records") if eval_df is not None else []

    data = {
        "user_id": user_id,
        "timestamp": datetime.now().isoformat(),
        "params": params,
        "scores": {k: float(v) for k, v in scores.items()},
        "eval_df": eval_df_records
    }

    # Eski dosya varsa oku, bozuksa sıfırla
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    else:
        existing = []

    # Yeni sonucu ekle
    existing.append(data)

    # Tekrar kaydet
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    return file_path

# ---------------- Eval LLM ve Embeddings ----------------
_groq_eval_llm = None
_sambanova_eval_llm = None
_embeddings = None

def get_eval_llm(model_name):
    global _groq_eval_llm
    global _sambanova_eval_llm
    
    if model_name == "llama3-70b-8192": 
        if _groq_eval_llm is None:
            _groq_eval_llm = LangchainLLMWrapper(
                ChatOpenAI( 
                    model_name=model_name,
                    temperature=0.0,
                    api_key=os.getenv("GROQ_API_KEY"),
                    base_url="https://api.groq.com/openai/v1"
                )
            )
        print("Eval LLM set to: ", model_name)
        return _groq_eval_llm
    elif model_name == "Meta-Llama-3.3-70B-Instruct":
        if _sambanova_eval_llm is None:
            _sambanova_eval_llm = LangchainLLMWrapper(
                ChatOpenAI(
                model_name=model_name,
                temperature=0.0,
                api_key=os.getenv("SAMBA_API_KEY"),
                base_url="https://api.sambanova.ai/v1"
                )
            )
        print("Eval LLM set to: ", model_name)
        return _sambanova_eval_llm
    else:
        raise ValueError(f"Unsupported model: {model_name}")

def close_eval_llm(model_name):
    """LLM bağlantısını kapatır"""
    global _groq_eval_llm
    global _sambanova_eval_llm
    
    if model_name == "llama3-70b-8192" and _groq_eval_llm:
        _groq_eval_llm = None
        print(f"Closed LLM connection for {model_name}")
    elif model_name == "Meta-Llama-3.3-70B-Instruct" and _sambanova_eval_llm:
        _sambanova_eval_llm = None
        print(f"Closed LLM connection for {model_name}")


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = MiniLMEmbeddings()
    return _embeddings


# ---------------- Run Evaluation ----------------
def run_evaluation(
    df: pd.DataFrame,
    user_id: str,
    *,
    top_k: int = 3,
    use_mmr: bool = False,
    search_type: str = "similarity",
    score_threshold: float = 0.0,
    rag_qa_model: str = "llama3.1:8b",
    rag_eval_model: str = None,
    rag_temperature: float = 0.0,
    use_sub_queries: bool = False,
    sub_queries_value: int = None,
    use_reranker: bool = False,
    reranker_model_name: str = None,
    reranker_top_n: int = None,
    selected_files: List[str] = None
):
    records = []
    per_scores = []

    # Eval LLM ve embeddings'i bir kez hazırla
    eval_llm = get_eval_llm(rag_eval_model)
    embeddings = get_embeddings()
    
    try:
        # Her soru için ayrı değerlendir ve aynı kullanıcı+aynı soru dosyasına ekle
        for _, row in df.iterrows():
            generate_answer = True

            rag_out = rag_answer(
                query=row["query"],
                top_k=top_k,
                use_mmr=use_mmr,
                search_type=search_type,
                score_threshold=score_threshold,
                collection_name="documents",
                user_id=user_id,
                llm_backend="ollama",
                model_name="llama3.1:8b",
                temperature=rag_temperature,
                generate_answer=generate_answer,
                use_sub_queries=use_sub_queries,
                sub_queries_value=sub_queries_value,
                use_reranker=use_reranker,
                reranker_model_name=reranker_model_name,
                reranker_top_n=reranker_top_n,
                selected_files=selected_files
            )

            answer = collect_streaming_response(rag_out["streaming_response"]) if generate_answer else ""
            contexts = [doc.page_content for doc in rag_out["sources"]]

            rec = {
                "user_input": str(row["query"]),
                "response": str(answer),
                "retrieved_contexts": [str(c) for c in contexts],
                "reference": str(row["expected_answer"])
            }
            records.append(rec)

            single_df = pd.DataFrame([rec])
            dataset = EvaluationDataset.from_pandas(single_df)
            
            single_df_text = single_df.to_string()
            tokens = count_tokens(single_df_text, rag_eval_model)
            rate_limiters[rag_eval_model].wait(tokens)
                
            result = evaluate(dataset, metrics=[context_precision, faithfulness, answer_relevancy], llm=eval_llm, embeddings=embeddings)
            single_scores = result.scores[0]

            per_scores.append(single_scores)

            params = {
                "top_k": top_k,
                "use_mmr": use_mmr,
                "search_type": search_type,
                "score_threshold": score_threshold,
                "use_reranker": bool(use_reranker),
                "reranker_model_name": reranker_model_name,
                "reranker_top_n": reranker_top_n,
                "use_sub_queries": bool(sub_queries_value is not None and sub_queries_value != 0),
                "sub_queries_value": sub_queries_value,
                "selected_files": selected_files,
                "rag_qa_model": rag_qa_model,
                "rag_eval_model": rag_eval_model,
                "rag_temperature": rag_temperature,
                "query": str(row["query"]),
            }

            json_file = save_eval_to_json(single_df, single_scores, params, user_id)
            st.info(f"Kaydedildi → {json_file}")

            

    finally:
        # Tüm işlem sonunda LLM bağlantısını kapat
        pass

    # Özet skor (ortalama) döndür
    summary = {}
    if per_scores:
        keys = set().union(*[s.keys() for s in per_scores])
        for k in keys:
            vals = [s.get(k) for s in per_scores if isinstance(s.get(k), (int, float))]
            if vals:
                summary[k] = sum(vals) / len(vals)

    st.success("Değerlendirmeler kaydedildi.")
    return pd.DataFrame(records), summary
