# rag.py
# Compatible with: langchain 1.3.x, langchain-community 0.4.x, langchain-core 1.4.x

import os
import fitz  # PyMuPDF

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

from rag_strategies import summarize, count_tokens

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL  = "gemma3:4b"


# ─────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────

def load_pdf(file_path: str) -> list[dict]:
    doc = fitz.open(file_path)
    return [
        {"page_num": i + 1, "text": page.get_text()}
        for i, page in enumerate(doc)
    ]

def _get_index_path(pdf_name: str) -> str:
    safe = pdf_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    return os.path.join(os.path.dirname(__file__), f".index_{safe}")


def _pages_to_docs(pages: list[dict]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "],
    )
    docs = []
    for page in pages:
        chunks = splitter.create_documents(
            texts=[page["text"]],
            metadatas=[{"page": page["page_num"]}],
        )
        docs.extend(chunks)
    return docs


def build_index(pages: list[dict], pdf_name: str = ""):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    index_path = _get_index_path(pdf_name) if pdf_name else None

    if index_path and os.path.exists(index_path):
        print(f"[index] loading cached index from {index_path}")
        vectorstore = FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )
        docs = _pages_to_docs(pages)
        return vectorstore, docs

    print(f"[index] embedding with {EMBED_MODEL}...")
    docs = _pages_to_docs(pages)
    vectorstore = FAISS.from_documents(docs, embeddings)

    if index_path:
        vectorstore.save_local(index_path)
        print(f"[index] saved to {index_path}")

    return vectorstore, docs


def query_pdf(vectorstore, question: str) -> tuple[str, list]:
    # 1. Retrieve relevant chunks
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 15},
    )
    source_docs = retriever.invoke(question)

    # 2. Build context string from retrieved chunks
    context = "\n\n".join(doc.page_content for doc in source_docs)

    # 3. Build prompt manually
    prompt = PromptTemplate.from_template("""Answer using only the context provided.
If the answer is not present, say "I don't have enough information in this document."
Cite page numbers when possible.

Context:
{context}

Question: {question}

Answer:""")

    filled = prompt.format(context=context, question=question)

    # 4. Call LLM directly
    llm = Ollama(model=CHAT_MODEL, temperature=0.2)
    answer = llm.invoke(filled)

    return answer, source_docs


_SUMMARIZE_KEYWORDS = {
    "summarize", "summary", "overview", "tldr", "tl;dr",
    "brief", "outline", "gist", "highlights", "key points",
    "main points", "what is this about", "what does this cover",
    "give me the gist", "break it down",
}

def classify_intent(text: str) -> str:
    lowered = text.lower()
    if any(kw in lowered for kw in _SUMMARIZE_KEYWORDS):
        return "summarize"
    return "qna"


# ─────────────────────────────────────────────────────────────
# Main router
# ─────────────────────────────────────────────────────────────

def route_query(
    vectorstore,
    all_docs:   list,
    user_input: str,
    strategy:   str = "auto",
) -> tuple[str, list]:
    intent = classify_intent(user_input)

    if intent == "summarize":
        answer = summarize(all_docs, strategy=strategy)
        return answer, []

    return query_pdf(vectorstore, user_input)