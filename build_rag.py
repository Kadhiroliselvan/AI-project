import os
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

# ---------- CONFIG ----------
EMBED_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"
PDF_FOLDER = "uploaded_files"

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "question_embeddings"
COLLECTION_NAME = "embedding_data"

# ---------- CONNECT MONGODB ----------
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

print("✅ Connected to MongoDB")

# ---------- LOAD EMBEDDER ----------
embedder = SentenceTransformer(EMBED_MODEL_PATH)

# ---------- PDF TEXT EXTRACTION ----------
def extract_text_from_pdf(path):
    text = ""
    reader = PdfReader(path)
    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        except:
            continue
    return text

# ---------- CHUNKING ----------
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if len(" ".join(current)) >= chunk_size:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))

    return chunks

# ---------- MAIN PIPELINE ----------
pdf_files = os.listdir(PDF_FOLDER)

for file in pdf_files:
    if not file.lower().endswith(".pdf"):
        continue

    # 🔴 DUPLICATE CHECK
    existing = collection.find_one({"file_name": file})

    if existing:
        print(f"⏭️ Skipping {file} (already embedded)")
        continue

    print(f"\n📄 Processing: {file}")
    pdf_path = os.path.join(PDF_FOLDER, file)

    text = extract_text_from_pdf(pdf_path)

    if not text.strip():
        print(f"⚠️ No text found in {file}, skipping")
        continue

    chunks = chunk_text(text)
    print(f"🧩 Generated {len(chunks)} chunks")

    embeddings = embedder.encode(chunks, show_progress_bar=True).tolist()

    docs = []
    for i, chunk in enumerate(chunks):
        docs.append({
            "file_name": file,
            "chunk_id": i,
            "text": chunk,
            "embedding": embeddings[i]
        })

    collection.insert_many(docs)
    print(f"✅ Stored {len(docs)} embeddings for {file}")

print("\n🎉 DONE! No duplicate embeddings inserted.")