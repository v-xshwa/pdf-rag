# app.py
import streamlit as st
import tempfile, os
from rag import load_pdf, build_index, route_query, count_tokens

# st.write("app loaded")

st.set_page_config(page_title="PDF Chat", page_icon="📄", layout="wide")


with st.sidebar:
    st.title("⚙️ Settings")

    strategy = st.selectbox(
        "Summarization strategy",
        ["auto", "stuff", "map_reduce", "hierarchical", "tree"],
        help=(
            "auto         → picks by doc size\n"
            "stuff        → one prompt (tiny docs, <3k tokens)\n"
            "map_reduce   → parallel chunks, single reduce\n"
            "hierarchical → sequential rolling refine\n"
            "tree         → parallel adjacent merges (best for large docs)"
        ),
    )

    st.markdown("---")
    st.markdown("**Chat model:** `gemma3:4b`")
    st.markdown("**Embed model:** `nomic-embed-text`")
    st.caption("Index is cached to disk — re-upload skips re-embedding.")

    # Cache management
    st.markdown("---")
    if st.button("🗑️ Clear index cache", use_container_width=True):
        import glob
        removed = 0
        for path in glob.glob(".index_*"):
            import shutil
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
        st.success(f"Cleared {removed} cached index(es).")

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
st.title("📄 PDF Chat")
st.caption("Ask questions or say *summarize* — strategy auto-adjusts to doc size.")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    new_file = st.session_state.get("filename") != uploaded.name

    if new_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(uploaded.read())
            tmp_path = f.name

        with st.spinner("Loading & indexing PDF..."):
            pages = load_pdf(tmp_path)

            # pdf_name passed so build_index can cache/load by filename
            vectorstore, all_docs = build_index(pages, pdf_name=uploaded.name)

            st.session_state.vectorstore    = vectorstore
            st.session_state.all_docs       = all_docs
            st.session_state.filename       = uploaded.name
            st.session_state.messages       = []
            st.session_state.token_estimate = count_tokens(all_docs)

        os.unlink(tmp_path)

    # ── Doc stats bar ────────────────────────────────────────
    tokens = st.session_state.token_estimate
    if   tokens < 3_000:  auto_strat = "stuff"
    elif tokens < 10_000: auto_strat = "hierarchical"
    else:                 auto_strat = "tree"

    col1, col2, col3 = st.columns(3)
    col1.metric("Pages", len(st.session_state.all_docs) // 10 or "—")
    col2.metric("~Tokens", f"{tokens:,}")
    col3.metric(
        "Strategy",
        strategy if strategy != "auto" else f"auto → {auto_strat}"
    )

    st.divider()

    # ── Chat history ─────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("pages"):
                st.caption(f"📄 Sources: pages {msg['pages']}")

    # ── Chat input ───────────────────────────────────────────
    if prompt := st.chat_input("Ask a question or type 'summarize'..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = route_query(
                    st.session_state.vectorstore,
                    st.session_state.all_docs,
                    prompt,
                    strategy=strategy,   # pass sidebar choice directly
                )

            st.write(answer)

            pages_cited = []
            if sources:
                pages_cited = sorted({d.metadata["page"] for d in sources})
                st.caption(f"📄 Sources: pages {pages_cited}")

        st.session_state.messages.append({
            "role":    "assistant",
            "content": answer,
            "pages":   pages_cited,
        })