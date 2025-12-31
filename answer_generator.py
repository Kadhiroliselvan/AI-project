# backend/answer_generator.py

import os
import numpy as np
from sentence_transformers import SentenceTransformer, util
from pymongo import MongoClient
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ---------- LOAD EMBEDDING MODEL ----------
EMBED_MODEL_PATH = "models/embedder"
embedder = SentenceTransformer(EMBED_MODEL_PATH)

# ---------- LOAD LLM MODEL ----------
LLM_PATH = "models/llm"

tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    LLM_PATH,
    dtype=torch.float16,
    device_map="auto"
)

# ---------- MONGODB CONNECTION ----------
client = MongoClient(os.getenv("MONGO_URI", "mongodb://localhost:27017/"))
db = client["question_embeddings"]
collection = db["embedding_data"]


# ---------------------------------------------------------
# STEP 1: RETRIEVE TOP CHUNKS
# ---------------------------------------------------------
def retrieve_chunks(query, top_k=3):
    query_emb = embedder.encode(query).astype(np.float32)

    docs = list(collection.find({}, {"embedding": 1, "text": 1, "file_name": 1}))

    similarities = []
    for d in docs:
        emb = np.array(d["embedding"], dtype=np.float32)
        score = util.cos_sim(query_emb, emb).item()

        similarities.append({
            "score": score,
            "text": d["text"],
            "file": d["file_name"]
        })

    similarities = sorted(similarities, key=lambda x: x["score"], reverse=True)
    return similarities[:top_k]


# ---------------------------------------------------------
# STEP 2: STRICT RAG ANSWER GENERATION
# ---------------------------------------------------------
def generate_answer(question):
    top_chunks = retrieve_chunks(question)

    # ❌ If no embeddings exist
    if not top_chunks:
        return "I cannot answer from the given context."

    # ❌ Confidence too low → STOP hallucination
    if top_chunks[0]["score"] < 0.30:
        return "I cannot answer from the given context."

    # Combine context
    context = "\n".join([c["text"] for c in top_chunks])

    # Strict prompt
    prompt = f"""
You are a STRICT RAG (Retrieval-Augmented Generation) system.

RULES:
- Use ONLY the context given below.
- Copy exact phrases if possible.
- DO NOT use outside knowledge.
- DO NOT guess.
- If the answer is not found in context, reply EXACTLY:
  "I cannot answer from the given context."
- Answer in 1–3 sentences maximum.

### CONTEXT:
{context}

### QUESTION:
{question}

### ANSWER:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False,   # <—— IMPORTANT: disables hallucination
        temperature=0.0     # <—— super strict
    )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)

    # Extract only the final answer part
    if "### ANSWER:" in answer:
        answer = answer.split("### ANSWER:")[-1].strip()

    return answer


# ---------------------------------------------------------
# TESTING
# ---------------------------------------------------------
if __name__ == "__main__":
    q = input("\nAsk a question: ")
    ans = generate_answer(q)
    print("\n-------------- AI ANSWER --------------\n")
    print(ans)
