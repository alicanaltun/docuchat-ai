# src/qa_generator.py
import pandas as pd
from src.query_handler import _get_llm

QA_generation_prompt = """
You are an assistant that generates a single high-quality question-answer (QA) pair from the provided context for RAG evaluation.

Rules:
- Produce exactly ONE QA pair.
- The question should be natural, meaningful, and retrieval/synthesis-oriented (prefer: How..., Why..., Explain..., Describe..., What are the key..., Compare..., List...).
- The question must be fully answerable using only the provided context. If the context lacks enough info, respond with NOTHING (empty string).
- The answer must be substantive: 3–6 sentences, concise but explanatory, and strictly grounded in the context.
- The Answer text must appear on the SAME LINE after "Answer:" (no newline characters inside the answer).
- Use exactly these headings (capitalization and punctuation must match):
  Factoid question: <your question here>
  Answer: <3–6 sentence answer on the SAME LINE>
- Keep the language the same as the context (detect language automatically).
- Do NOT include phrases like "according to the passage" in the question.

Now the context:
{context}

Produce output now.
"""

def generate_qa_pairs(chunks, source_file, llm_backend="groq", model_name="llama-3.3-70b-versatile", max_qas=2):
    """Chunk listesinden QA çiftleri üretir"""
    llm = _get_llm(llm_backend, model_name, 0.0)
    qa_data = []

    for i, chunk in enumerate(chunks):
        prompt = QA_generation_prompt.format(context=chunk)
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)

        try:
            q_line = [line for line in text.splitlines() if line.lower().startswith("factoid question")][0]
            a_line = [line for line in text.splitlines() if line.lower().startswith("answer")][0]
            question = q_line.split(":", 1)[1].strip()
            answer = a_line.split(":", 1)[1].strip()
            qa_data.append({
                "query": question,
                "expected_answer": answer,
                "relevant_files": source_file
            })
        except Exception:
            continue

        if len(qa_data) >= max_qas:
            break

    return qa_data

def save_qa_to_csv(qa_data, output_path="eval_questions.csv"):
    df = pd.DataFrame(qa_data)
    df.to_csv(output_path, index=False)
    return output_path
