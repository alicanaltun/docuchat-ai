from typing import List, Optional
from src.embedding import get_embedder
from src.vector_store import load_chroma
import os
from langchain_groq import ChatGroq

# LangChain 0.3+ (LCEL)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

## Retriever
# chunk'i formatlama
def _format_docs(docs: List) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        # Eğer d Document değilse, str olarak kullan
        if hasattr(d, "page_content"):
            content = d.page_content
            src = d.metadata.get("filename", "bilinmiyor")
        else:
            content = str(d)
            src = "bilinmiyor"
        parts.append(f"[{i}] Kaynak: {src}\n{content}")
    return "\n\n---\n\n".join(parts)


## LLM seçimi
def _get_llm(backend: str, model_name: str, temperature: float):
    backend = (backend or "").lower()
    if backend == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    elif backend == "groq":
        #Api Key ile ChatGroq'u oluştur
        return ChatGroq(model=model_name, temperature=temperature, api_key=os.getenv("GROQ_API_KEY"))
    elif backend == "openai":
        #return ChatOpenAI(model=model_name, temperature=temperature)
        pass
    else:
        raise ValueError(f"Unsupported backend: {backend}")

## Retriever oluşturma
def _build_retriever(
    top_k: int,
    search_type: str,
    score_threshold: float,
    collection_name: str,
    user_id: str,
    selected_files: Optional[List[str]] = None
):
    embedder = get_embedder()
    vectordb = load_chroma(embedder, collection_name=collection_name)

    # Filtre listesi oluştur
    filter_list = [{"user_id": user_id}]
    if selected_files:
        filter_list.append({"filename": {"$in": selected_files}})
    
    # Chroma filtre parametresi
    filter_dict = {"$and": filter_list} if len(filter_list) > 1 else filter_list[0]

    # Retriever tipi ve parametreler
    if (score_threshold or 0) > 0 and (search_type != "mmr"):
        r_type = "similarity_score_threshold"
        search_kwargs = {"k": top_k, "score_threshold": float(score_threshold), "filter": filter_dict}
    else:
        r_type = "mmr" if search_type == "mmr" else "similarity"
        search_kwargs = {"k": top_k, "filter": filter_dict}
        
    return vectordb.as_retriever(search_type=r_type, search_kwargs=search_kwargs)


## RAG chain oluşturma
def _build_rag_chain(llm, retriever):
    system_msg = (
        "You are a helpful Retrieval-Augmented Generation (RAG) assistant.\n"
        "You will receive a user question and relevant context documents.\n"
        "- Detect the language of the user's question (Turkish or English).\n"
        "- Answer in the same language as the question.\n"
        "- Use only the provided context to answer.\n"
        "- If the answer is not in the context, clearly say so.\n"
        "- Keep the answer clear and concise.\n"
        "- If needed, cite sources in [number] format matching the context list."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            (
                "human",
                "Question:\n{question}\n\n"
                "Context (numbered chunks):\n{context}"
            ),
        ]
    )

    chain = {
        "context": retriever | _format_docs,
        "question": RunnablePassthrough()
    } | prompt | llm | StrOutputParser()

    return chain

## RAG cevap oluşturma
def rag_answer(
    query: str,
    *,
    top_k: int = 3,
    use_mmr: bool = False,
    search_type: str = "similarity",
    score_threshold: float = 0.0,
    collection_name: str = "documents",
    user_id: str = None,
    selected_files: Optional[List[str]] = None,
    llm_backend: str = "ollama",
    model_name: str = "llama3.1:8b",
    temperature: float = 0.0,
    use_sub_queries: bool = False,
    sub_queries_value: Optional[int] = None,
    use_reranker: bool = False,
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    reranker_top_n: Optional[int] = None,
    generate_answer: bool = True
) -> dict:
    """
    Streaming response için generator döndürür
    """
    try:
        retriever = _build_retriever(
            top_k=top_k,
            search_type=("mmr" if use_mmr else search_type),
            score_threshold=score_threshold,
            collection_name=collection_name,
            user_id=user_id,
            selected_files=selected_files
        )
        
        llm = _get_llm(llm_backend, model_name, temperature)
        
        if use_sub_queries:
            from src.query_translator import generate_sub_queries
            sub_queries = generate_sub_queries(query, top_k=sub_queries_value)
            print("Sub-queries döndürüldü")
        else:
            sub_queries = None

        # Sub-queries varsa hepsi için chunk çek
        queries_to_use = sub_queries or [query]
        all_docs = []
        for q in queries_to_use:
            docs = retriever.get_relevant_documents(q)
            all_docs.extend(docs)

        # Duplicate chunk'ları temizle
        unique_docs = {d.page_content: d for d in all_docs}.values()
        
        from src.reranker import rerank
        if use_reranker:
            print("Reranking...")
            print(reranker_model_name)
            reranked_docs = rerank(
                query = query,
                documents = list(unique_docs),
                model_name = reranker_model_name,
                top_n = (reranker_top_n or top_k)
            )
            selected_docs = reranked_docs
        else:
            selected_docs = list(unique_docs)[:top_k]
            
        if generate_answer is False:
            return {"sources": list(selected_docs), "streaming_response": None}

        # Chunk'ları formatla
        context = _format_docs(list(selected_docs))

        # Chain yerine direkt prompt ile LLM'e gönder
        system_msg = (
            "You are a helpful Retrieval-Augmented Generation (RAG) assistant.\n"
            "Answer based only on the provided context.\n"
            "Cite sources in [number] format matching the context list."
        )
        final_prompt = f"{system_msg}\n\nQuestion:\n{query}\n\nContext (numbered chunks):\n{context}"

        # Streaming response için LLM'i invoke et
        if hasattr(llm, 'stream'):
            # Streaming destekleniyorsa
            streaming_response = llm.stream(final_prompt)
        else:
            # Streaming desteklenmiyorsa normal invoke
            response = llm.invoke(final_prompt)
            # String response'u generator'a çevir
            def string_to_generator(text):
                yield text
            streaming_response = string_to_generator(response.content if hasattr(response, 'content') else str(response))

        return {
            "streaming_response": streaming_response,
            "sources": list(selected_docs)
        }

    except Exception as e:
        raise Exception(f"RAG answer hatası: {e}")
