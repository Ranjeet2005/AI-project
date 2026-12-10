# AI RESEARCH & DOCUMENT INTELLIGENCE COPILOT — GOOGLE COLAB
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "sentence-transformers", "faiss-cpu", "pypdf", "python-docx", "google-genai"])

import json, re, numpy as np, faiss, torch
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from google.colab import files
from IPython.display import display, Markdown
from getpass import getpass

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
model = SentenceTransformer("all-MiniLM-L6-v2", device=device)

print("Upload PDF, DOCX or TXT files:")
uploaded = files.upload()
if not uploaded:
    raise ValueError("Upload at least one PDF, DOCX or TXT file.")

def extract_document(filename):
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        reader = PdfReader(filename)
        return "\n\n".join(
            f"[Page {i+1}]\n{p.extract_text() or ''}"
            for i, p in enumerate(reader.pages)
        ).strip()
    if ext == "docx":
        doc = Document(filename)
        return "\n".join(p.text for p in doc.paragraphs).strip()
    if ext == "txt":
        with open(filename, encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    print("Skipping unsupported file:", filename)
    return ""

documents = []
for filename in uploaded:
    content = extract_document(filename)
    if content:
        documents.append({"source": filename, "text": content})
        print("Read:", filename)
if not documents:
    raise ValueError("No readable text found in uploaded files.")

def create_chunks(text, chunk_size=180, overlap=35):
    words = re.findall(r"\S+", text)
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        part = " ".join(words[start:end])
        if part:
            chunks.append(part)
        if end == len(words):
            break
        start = end - overlap
    return chunks

chunks = []
for doc in documents:
    for n, part in enumerate(create_chunks(doc["text"])):
        chunks.append({"source": doc["source"], "chunk_id": n, "text": part})
if not chunks:
    raise ValueError("No text chunks were created.")

texts = [x["text"] for x in chunks]
vectors = model.encode(texts, convert_to_numpy=True,
                       normalize_embeddings=True, show_progress_bar=True)
vectors = np.asarray(vectors, dtype="float32")
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
print("Indexed chunks:", index.ntotal)

def retrieve(question, top_k=5):
    q = model.encode([question], convert_to_numpy=True,
                     normalize_embeddings=True).astype("float32")
    k = min(top_k, index.ntotal)
    scores, ids = index.search(q, k)
    found = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            found.append(item)
    return found

gemini_client = None
try:
    key = getpass("Gemini API key (Enter to skip): ").strip()
    if key:
        from google import genai
        gemini_client = genai.Client(api_key=key)
        print("Gemini connected.")
    else:
        print("Gemini skipped. Semantic search remains available.")
except Exception as e:
    print("Gemini setup issue:", e)

def answer_question(question, top_k=5):
    found = retrieve(question, top_k)
    if not found:
        return "No relevant passages found.", []
    context = "\n\n---\n\n".join(
        f"Source: {x['source']}\nChunk: {x['chunk_id']}\n{x['text']}"
        for x in found
    )
    if gemini_client:
        prompt = f"""Answer using ONLY the context. If the answer is absent,
say the uploaded documents do not contain it. Do not invent facts.
Mention source filenames.

CONTEXT:
{context}

QUESTION:
{question}"""
        try:
            result = gemini_client.models.generate_content(
                model="gemini-2.5-flash", contents=prompt)
            return result.text or "Gemini returned an empty answer.", found
        except Exception as e:
            print("Gemini request failed; returning retrieved passages:", e)
    return "Gemini is unavailable. Relevant passages:\n\n" + context, found

print("\nCOPILOT READY. Ask questions; type exit to stop.")
while True:
    question = input("\nQuestion: ").strip()
    if question.lower() in {"exit", "quit", "stop"}:
        break
    if not question:
        print("Please enter a question.")
        continue
    answer, sources = answer_question(question)
    display(Markdown("## Answer\n\n" + answer))
    display(Markdown("## Retrieved sources"))
    for s in sources:
        print(f"{s['source']} | chunk {s['chunk_id']} | similarity {s['score']:.3f}")

faiss.write_index(index, "document_index.faiss")
with open("document_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)
print("Saved index and metadata.")
files.download("document_index.faiss")
files.download("document_chunks.json")
