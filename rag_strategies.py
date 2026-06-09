# rag_strategies.py
# Summarization strategies for local LLMs (Ollama + Gemma 3 4B)
# Tuned for: Ryzen 7 3750H | 16GB RAM | GTX 1660 Ti Max-Q 6GB VRAM

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

OLLAMA_URL  = "http://localhost:11434/api/generate"
CHAT_MODEL  = "gemma3:4b"

# 1660 Ti Max-Q sits at ~5GB with gemma3:4b loaded.
# num_ctx 4096 keeps KV cache from spilling to RAM.
# workers=2 avoids GPU contention — 1 GPU, parallel calls
# just queue up anyway; 2 is the sweet spot for this hardware.
LLM_OPTIONS = {
    "temperature": 0.3,
    "num_ctx":     4096,
    "num_gpu":     99,      # force all layers onto GPU
}
WORKERS = 2


# ─────────────────────────────────────────────────────────────
# Core LLM call
# ─────────────────────────────────────────────────────────────

def llm(prompt: str) -> str:
    """Single blocking LLM call to Ollama. Returns response text."""
    resp = requests.post(OLLAMA_URL, json={
        "model":   CHAT_MODEL,
        "prompt":  prompt,
        "stream":  False,
        "options": LLM_OPTIONS,
    })
    resp.raise_for_status()
    return resp.json()["response"].strip()


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def chunk_documents(docs: list, group_size: int = 8) -> list[list]:
    """Group flat LangChain doc list into sublists of group_size."""
    return [docs[i:i + group_size] for i in range(0, len(docs), group_size)]


def docs_to_text(docs: list) -> str:
    return "\n\n".join(d.page_content for d in docs)


def count_tokens(docs: list) -> int:
    """Rough estimate: 1 token ≈ 4 chars."""
    return sum(len(d.page_content) for d in docs) // 4


# ─────────────────────────────────────────────────────────────
# Strategy 1 — MAP-REDUCE
# ─────────────────────────────────────────────────────────────
#
#  [C1][C2]...[CN]           ← chunks, summarized in parallel
#    ↓   ↓      ↓
#  [S1][S2]...[SN]           ← independent summaries (no cross-awareness)
#         ↓
#  [S1+S2+...+SN] → FINAL   ← one reduce call stitches them together
#
#  Fast. All map calls are parallel. Loses cross-chunk connections
#  because each chunk is summarized with no knowledge of the others.

def _map_chunk(args: tuple) -> tuple[int, str]:
    idx, chunk_docs = args
    text = docs_to_text(chunk_docs)
    summary = llm(
        f"Summarize this excerpt in 3-4 sentences. Be factual and concise.\n\n{text}"
    )
    return idx, summary


def summarize_map_reduce(all_docs: list) -> str:
    groups = chunk_documents(all_docs, group_size=8)
    total  = len(groups)
    print(f"[map-reduce] {total} groups → parallel map")

    summaries = [""] * total
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(_map_chunk, (i, g)): i for i, g in enumerate(groups)}
        for fut in as_completed(futures):
            idx, s = fut.result()
            summaries[idx] = s
            print(f"  mapped {idx + 1}/{total}")

    print("[map-reduce] reduce phase")
    combined = "\n\n---\n\n".join(f"Section {i+1}:\n{s}" for i, s in enumerate(summaries))
    return llm(f"""You are given summaries of sections of a document.
Produce a single coherent summary covering:
- Main topic and purpose
- Key points (bullet list)
- Conclusions or takeaways

Do not invent information not present in the sections.

Sections:
{combined}""")


# ─────────────────────────────────────────────────────────────
# Strategy 2 — HIERARCHICAL (REFINE)
# ─────────────────────────────────────────────────────────────
#
#  running = ""
#  Step 1: [running=""] + [C1] → R1
#  Step 2: [R1]         + [C2] → R2   ← R1 informs how C2 is interpreted
#  Step 3: [R2]         + [C3] → R3
#  ...
#  Step N: [R(N-1)]     + [CN] → FINAL
#
#  Cross-chunk reasoning survives — by step 7, the model knows what
#  was said in steps 1-6. Strictly sequential; no parallelism possible.
#  Primacy bias: C1 shapes R1 which shapes everything downstream.
#  On 1660 Ti Max-Q: later steps grow context → watch for VRAM spill.
#  Use only for docs under ~10k tokens on this hardware.




def summarize_hierarchical(all_docs: list) -> str:
    groups  = chunk_documents(all_docs, group_size=8)
    total   = len(groups)
    running = ""
    print(f"[hierarchical] {total} groups → sequential refine")

    for i, group_docs in enumerate(groups):
        text = docs_to_text(group_docs)
        print(f"  refining {i + 1}/{total}")

        if not running:
            running = llm(
                f"Summarize this opening section in 4-5 sentences:\n\n{text}"
            )
        else:
            running = llm(f"""Update the running summary below to incorporate the new section.
Keep it to 5-7 sentences. Do not repeat yourself. Do not add invented details.

Running summary:
{running}

New section:
{text}

Updated summary:""")

    return running


# ─────────────────────────────────────────────────────────────
# Strategy 3 — TREE (Hierarchical Map-Reduce)
# ─────────────────────────────────────────────────────────────
#
#  Level 0: [C1][C2][C3][C4][C5][C6][C7][C8]   ← raw groups
#
#  Level 1 (parallel, merge neighbors):
#           [C1+C2] [C3+C4] [C5+C6] [C7+C8]
#              ↓       ↓       ↓       ↓
#           [S12]   [S34]   [S56]   [S78]
#
#  Level 2 (parallel):
#           [S12+S34]       [S56+S78]
#               ↓               ↓
#            [S1234]         [S5678]
#
#  Level 3: [S1234+S5678] → FINAL
#
#  Key insight: only ADJACENT summaries are ever merged.
#  S12 knows C1+C2, S34 knows C3+C4 — so merging them preserves
#  local narrative. Flat map-reduce merges S1 with S8 (strangers).
#  Tree depth = log2(n). Mostly parallel. Best tradeoff on this hardware.

def _merge_pair(args: tuple) -> tuple[int, str]:
    idx, left, right = args
    merged = llm(f"""Merge these two adjacent section summaries into one coherent summary.
Preserve all key information. Stay under 6 sentences.
Left section comes before right in the document.

Left:
{left}

Right:
{right}

Merged:""")
    return idx, merged


def summarize_tree(all_docs: list) -> str:
    groups = chunk_documents(all_docs, group_size=8)
    print(f"[tree] {len(groups)} groups → building merge tree")

    # Level 0: map each group independently (same as map-reduce map phase)
    current = [""] * len(groups)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(_map_chunk, (i, g)): i for i, g in enumerate(groups)}
        for fut in as_completed(futures):
            idx, s = fut.result()
            current[idx] = s
    print(f"  level 0 done: {len(current)} summaries")

    # Subsequent levels: merge adjacent pairs until 1 remains
    level = 1
    while len(current) > 1:
        pairs     = []
        next_lvl  = []

        for i in range(0, len(current) - 1, 2):
            pairs.append((len(next_lvl), current[i], current[i + 1]))
            next_lvl.append("")

        # Odd one out — carry forward unpaired (don't drop it)
        unpaired = current[-1] if len(current) % 2 == 1 else None

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(_merge_pair, p): p[0] for p in pairs}
            for fut in as_completed(futures):
                idx, merged = fut.result()
                next_lvl[idx] = merged

        if unpaired:
            next_lvl.append(unpaired)

        print(f"  level {level} done: {len(next_lvl)} summaries")
        current = next_lvl
        level  += 1

    return current[0]


# ─────────────────────────────────────────────────────────────
# Auto-router — picks strategy by token count
# ─────────────────────────────────────────────────────────────
#
#  Thresholds are conservative for 1660 Ti Max-Q (6GB VRAM).
#  Hierarchical ceiling is lower than a 24GB card would use
#  because the growing context window risks VRAM spill here.

def summarize(all_docs: list, strategy: str = "auto") -> str:
    """
    Main entry point called from rag.py.

    strategy:
        "auto"          picks by doc size (recommended)
        "stuff"         one prompt — tiny docs only (<3k tokens)
        "map_reduce"    parallel map + single reduce
        "hierarchical"  sequential rolling refine
        "tree"          parallel adjacent-pair merges (best for large docs)
    """
    tokens = count_tokens(all_docs)
    print(f"[summarize] ~{tokens:,} tokens | strategy='{strategy}'")

    if strategy == "auto":
        if   tokens < 3_000:  strategy = "stuff"
        elif tokens < 10_000: strategy = "hierarchical"
        else:                 strategy = "tree"

    print(f"[summarize] running: {strategy}")

    if strategy == "stuff":
        return llm(f"""Summarize this document:
- Main topic and purpose
- Key points
- Conclusions

{docs_to_text(all_docs)}""")

    if strategy == "map_reduce":  return summarize_map_reduce(all_docs)
    if strategy == "hierarchical": return summarize_hierarchical(all_docs)
    if strategy == "tree":         return summarize_tree(all_docs)

    raise ValueError(f"Unknown strategy '{strategy}'. Use: auto / stuff / map_reduce / hierarchical / tree")