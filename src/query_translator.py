from langchain_core.output_parsers import StrOutputParser
import subprocess

def generate_sub_queries(query: str, top_k: int) -> list[str]:
    """
    Query'yi alt sorgulara böler.
    """
    template = """
    You are an AI assistant. Break down the input question into exactly {top_k} smaller, related sub-questions for information retrieval purposes.
    Rules:
    - Output exactly {top_k} sub-questions, one per line.
    - Each sub-question must be self-contained and able to retrieve relevant information independently.
    - Do NOT add numbering, explanations, labels, or extra text.
    - Each sub-question should be clear, concise, and meaningfully distinct from the others.
    Input Question: {question}
    """

    try:
        prompt = template.format(question=query, top_k=top_k)
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model="llama3.1:8b", temperature=0.0)
        chain = llm | StrOutputParser() | (lambda x: x.split("\n"))
        result = chain.invoke(prompt)
        return result
    finally:
        pass
        # İşlem bittikten sonra modeli durdur
        #subprocess.run(["ollama", "stop", "llama3.1:8b"])
