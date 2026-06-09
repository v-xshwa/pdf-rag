# PDF RAG - Chat and Summarization

A local PDF chat app built as a learning project to understand RAG (Retrieval-Augmented Generation) from the ground up. Upload a PDF, ask questions, or ask for a summary - everything runs locally, no API keys needed.

---

## What it does

- **Q&A** - ask questions about the document, get answers with page citations
- **Summarization** - auto-picks a strategy based on document size (stuff / map-reduce / hierarchical / tree)
- **Disk cache** - indexes are saved locally so re-opening the same PDF is instant
- **Fully local** - runs on your machine via Ollama, nothing leaves your device

---

## How it works

The pipeline is split into two distinct retrieval strategies depending on what you ask:

**Q&A** uses semantic search - embeds the question, finds the top 4 most relevant chunks via MMR retrieval, passes them to the LLM as context.

**Summarization** needs full document coverage, so vector search isn't useful here. Instead it routes to one of three strategies based on token count:

| Tokens | Strategy | Why |
|---|---|---|
| < 3,000 | Stuff | Fits in one prompt |
| 3k – 10k | Hierarchical (Refine) | Rolling context, sequential |
| > 10k | Tree | Parallel adjacent merges, best for large docs |

The tree strategy merges adjacent chunk summaries in a bracket-style structure (log2 depth), preserving local narrative flow while staying mostly parallel. This matters on constrained hardware where sequential calls add up.

---

## Stack

| Component | Model / Library |
|---|---|
| LLM | Gemma 3 4B via Ollama |
| Embeddings | nomic-embed-text via Ollama |
| Vector store | FAISS (CPU) |
| PDF parsing | PyMuPDF (fitz) |
| Framework | LangChain 1.x |
| UI | Streamlit |

---

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

---

## Setup

```bash
# Clone the repo
git clone https://github.com/yourusername/pdf-rag.git
cd pdf-rag

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Pull the required Ollama models
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

---

## Running

Make sure Ollama is running first:

```bash
ollama serve
```

Then in a separate terminal:

```bash
python -m streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## Project Structure

```
pdf-rag/
├── app.py                  # Streamlit UI
├── rag.py                  # Loading, indexing, Q&A retrieval, intent routing
├── rag_strategies.py       # Summarization strategies (stuff, map-reduce, hierarchical, tree)
├── requirements.txt
└── .gitignore
```

---

## Hardware tested on

Ryzen 7 3750H · 16GB RAM · GTX 1660 Ti Max-Q (6GB VRAM)

Indexing a ~350 page PDF takes 1–2 minutes with nomic-embed-text. Q&A responses take 4–8 seconds. Full summarization via tree strategy takes 6–10 minutes depending on document size.

---

## Notes

This is a learning project, not a production system. The goal was to understand RAG internals - why different retrieval strategies exist, where they break down, and what the real tradeoffs are on constrained hardware - rather than to wrap an existing framework.
