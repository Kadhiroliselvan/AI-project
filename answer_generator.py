import os
import numpy as np
from sentence_transformers import SentenceTransformer, util
from pymongo import MongoClient
from groq import Groq

# =========================
# CONFIG
# =========================
EMBED_MODEL_PATH = "models/embedder"
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "question_embeddings"
COLLECTION_NAME = "embedding_data"
GROQ_MODEL = "llama-3.1-8b-instant"

# =========================
# LOAD EMBEDDINGS MODEL
# =========================
embedder = SentenceTransformer(EMBED_MODEL_PATH)

# =========================
# CONNECT MONGODB
# =========================
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

# =========================
# GROQ CLIENT
# =========================
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# =========================
# RETRIEVE TOP CHUNKS
# =========================
def retrieve_chunks(query, top_k=3):
    query_emb = embedder.encode(query, convert_to_numpy=True)

    docs = list(collection.find({}, {"embedding": 1, "text": 1}))
    if not docs:
        return []

    scored = []
    for d in docs:
        emb = np.array(d["embedding"], dtype=np.float32)
        score = util.cos_sim(query_emb, emb).item()
        scored.append((score, d["text"]))

    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:top_k]

# =========================
# GENERATE ANSWER (RAG)
# =========================
def generate_answer(question):
    chunks = retrieve_chunks(question)

    if not chunks or chunks[0][0] < 0.30:
        return "I cannot answer from the given context."

    context = "\n".join([c[1] for c in chunks])

    prompt = f"""
You are a STRICT RAG system.

RULES:
- Use ONLY the provided context
- Do NOT use outside knowledge
- If answer not found, say:
  "I cannot answer from the given context."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a strict RAG assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        max_tokens=200
    )

    return response.choices[0].message.content.strip()

# =========================
# CONTINUOUS CHAT LOOP
# =========================
if __name__ == "__main__":
    print("\n🔹 RAG Chat Started")
    print("🔹 Type 'exit' or 'quit' to stop\n")

    while True:
        question = input("Ask a question: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("\n👋 Exiting chat. Bye!\n")
            break

        answer = generate_answer(question)
        print("\n---------------- ANSWER ----------------")
        print(answer)
        print("---------------------------------------\n")