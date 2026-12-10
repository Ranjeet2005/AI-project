# AI Research & Document Intelligence Copilot

An AI document assistant that reads PDF, DOCX and TXT files, splits text into chunks, creates Sentence Transformer embeddings, indexes them with FAISS, and retrieves relevant passages for questions. Optional Gemini integration generates natural-language answers grounded in retrieved context.

## Features
- PDF, DOCX and TXT ingestion
- Text extraction and overlapping chunks
- Sentence Transformers embeddings (`all-MiniLM-L6-v2`)
- FAISS semantic search with similarity scores
- Optional Gemini (`gemini-2.5-flash`) answer generation
- Retrieval-only fallback when Gemini is not configured
- Save FAISS index and chunk metadata
- Google Colab notebook with the complete code in one cell

## Google Colab quick start
1. Open https://colab.research.google.com/
2. Upload `notebooks/AI_Research_Document_Copilot.ipynb`.
3. Run the single code cell.
4. Upload PDF, DOCX or TXT documents when prompted.
5. Enter a Gemini API key if you have one; press Enter to skip.
6. Ask questions. Type `exit` to stop.

The first run downloads the embedding model. Use text-based PDFs; scanned PDFs need OCR first.

## Local Python usage
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

```python
from src.copilot import DocumentCopilot

copilot = DocumentCopilot()
copilot.add_files(["sample_docs/sample.txt"])
answer, sources = copilot.answer("What does this project do?")
print(answer)
copilot.save("artifacts")
```

Optional Gemini:
```python
copilot.connect_gemini("YOUR_GEMINI_API_KEY")
```
Never commit API keys to GitHub.

## Project structure
```text
AI_Research_Document_Copilot/
├── colab_single_cell.py
├── notebooks/AI_Research_Document_Copilot.ipynb
├── src/copilot.py
├── sample_docs/sample.txt
├── tests/test_chunking.py
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

## How it works
1. Extract text from documents.
2. Split text into overlapping chunks.
3. Generate dense embeddings.
4. Store normalized vectors in FAISS (inner product behaves like cosine similarity for normalized vectors).
5. Retrieve top-k relevant passages for a question.
6. Optionally send retrieved context to Gemini to generate a grounded answer.

## Limitations
- Scanned PDFs require OCR.
- Similarity scores indicate relevance, not guaranteed correctness.
- Verify important answers against original documents.
- Do not upload confidential documents to external services without authorization.
- Gemini is optional; the semantic retrieval feature works without it.

## GitHub portfolio extensions
Consider adding a FastAPI backend, Streamlit/React UI, OCR, persistent user/document database, retrieval evaluation metrics, Docker, CI tests, authentication, and secure secret management.
