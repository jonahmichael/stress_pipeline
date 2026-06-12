# agent/rag_retriever.py
#
# Query-time RAG retrieval.
# Takes a context dict (from Phase A) → natural language query
# → embed → FAISS search → return top-K chunks
#
# Used by Phase C (advice_chain.py) and Phase D (stress_agent.py)

import os
import sys
import json
import pickle
import numpy as np
import faiss

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

INDEX_DIR   = os.path.join(os.path.dirname(__file__),
                           'knowledge_base', 'faiss_index')
# EMBED_MODEL = 'all-MiniLM-L6-v2'
EMBED_MODEL = 'text-embedding-3-small'
TOP_K       = 4


# ── Load index (once at module level) ────────────────────────────────────────

def _load_index():
    index_path  = os.path.join(INDEX_DIR, 'index.faiss')
    chunks_path = os.path.join(INDEX_DIR, 'chunks.pkl')
    meta_path   = os.path.join(INDEX_DIR, 'meta.json')

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f'FAISS index not found at {index_path}\n'
            f'Run: python agent/knowledge_base/build_index.py'
        )

    index  = faiss.read_index(index_path)
    with open(chunks_path, 'rb') as f:
        chunks = pickle.load(f)
    with open(meta_path) as f:
        meta = json.load(f)

    return index, chunks, meta


_index, _chunks, _meta = _load_index()


# ── Embedding ─────────────────────────────────────────────────────────────────

def _embed_query(query_text):
    from openai import OpenAI
    import os
    client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
    response = client.embeddings.create(
        model='text-embedding-3-small',
        input=[query_text],
    )
    vec = np.array([response.data[0].embedding], dtype=np.float32)
    faiss.normalize_L2(vec)
    return vec


# ── Context → query string ────────────────────────────────────────────────────

def build_query_from_context(context):
    """
    Convert context JSON → natural language query for retrieval.
    Focuses on the features that are most abnormal.
    """
    verdict = context.get('verdict', {})
    interp  = context.get('interpretations', {})
    raw     = context.get('raw_features', {})
    warns   = context.get('warnings', [])

    result     = verdict.get('result', 'unknown')
    confidence = verdict.get('confidence', 0)

    # Build query from interpretations of abnormal features
    parts = [f'Driver stress detection result: {result} (confidence {confidence:.2f})']

    for feat, desc in interp.items():
        val = raw.get(feat, {}).get('value')
        if val is not None:
            parts.append(f'{feat}: {val} — {desc}')

    if warns:
        parts.append(f'Warnings: {"; ".join(warns[:2])}')

    query = '. '.join(parts)
    return query


# ── Main retrieval function ───────────────────────────────────────────────────

def retrieve(context, top_k=TOP_K):
    """
    Main entry point for Phase C and D.

    Parameters
    ----------
    context : dict  — output from agent/context_builder.py
    top_k   : int   — number of chunks to return

    Returns
    -------
    chunks : list of dicts, each with keys:
             text, source, chunk_id, score
    """
    query     = build_query_from_context(context)
    query_vec = _embed_query(query)

    scores, indices = _index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = _chunks[idx].copy()
        chunk['score'] = round(float(score), 4)
        results.append(chunk)

    return query, results


# ── Pretty print ──────────────────────────────────────────────────────────────

def print_results(query, results):
    print(f'\n  {"─"*56}')
    print(f'  RAG Retrieval Results')
    print(f'  {"─"*56}')
    print(f'  Query: {query[:120]}...')
    print(f'  {"─"*56}')
    for i, r in enumerate(results):
        print(f'\n  [{i+1}] Source : {r["source"]}  '
              f'(chunk {r["chunk_id"]})  score={r["score"]}')
        print(f'       {r["text"][:300].replace(chr(10), " ")}...')
    print(f'\n  {"─"*56}')


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Load a saved context JSON for testing
    context_path = os.path.join(
        os.path.dirname(__file__), 'context_test.json'
    )

    if not os.path.exists(context_path):
        print('No context_test.json found.')
        print('Run: python agent/context_builder.py first')
        sys.exit(1)

    with open(context_path) as f:
        context = json.load(f)

    print(f'\n  Loaded context: {context["session_label"]} '
          f'— {context["verdict"]["result"]}')

    query, results = retrieve(context, top_k=TOP_K)
    print_results(query, results)

    print(f'\n  Index stats:')
    print(f'    Total chunks : {_meta["n_chunks"]}')
    print(f'    Embed model  : {_meta["model"]}')
    print(f'    Documents    : {_meta["documents"]}')