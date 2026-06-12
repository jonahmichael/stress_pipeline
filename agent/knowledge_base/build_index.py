# agent/knowledge_base/build_index.py
#
# Chunks all documents in knowledge_base/ → embeds via sentence-transformers
# → builds FAISS index → saves to agent/knowledge_base/faiss_index/
#
# Run once before using the RAG retriever:
#   python agent/knowledge_base/build_index.py
#
# NOTE: Using sentence-transformers (local, free) instead of OpenAI embeddings.
# When OpenAI credits are available, switch EMBED_BACKEND = 'openai'
# and set EMBED_MODEL = 'text-embedding-3-small'

import os
import sys
import json
import pickle
import pdfplumber
import numpy as np
import faiss

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

DOCS_DIR   = os.path.dirname(__file__)
INDEX_DIR  = os.path.join(DOCS_DIR, 'faiss_index')
CHUNK_SIZE = 500
OVERLAP    = 50

# EMBED_BACKEND = 'local'                  # 'local' or 'openai'
# EMBED_MODEL   = 'all-MiniLM-L6-v2'      # local model
EMBED_BACKEND = 'openai'
EMBED_MODEL   = 'text-embedding-3-small'

# EMBED_MODEL = 'text-embedding-3-small' # openai model (when credits available)

os.makedirs(INDEX_DIR, exist_ok=True)


# ── Text extraction ───────────────────────────────────────────────────────────

def extract_pdf(path):
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texts.append(t.strip())
    return '\n'.join(texts)


def extract_txt(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def extract_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        return extract_pdf(path)
    elif ext in ('.txt', '.md'):
        return extract_txt(path)
    return ''


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text, source_name, chunk_chars=CHUNK_SIZE*4, overlap=OVERLAP*4):
    chunks   = []
    start    = 0
    chunk_id = 0

    while start < len(text):
        end   = min(start + chunk_chars, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > 100:
            chunks.append({
                'text'    : chunk,
                'source'  : source_name,
                'chunk_id': chunk_id,
            })
            chunk_id += 1
        start += chunk_chars - overlap

    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_chunks_local(chunks):
    """
    Embed using sentence-transformers (free, local, no API key needed).
    Model: all-MiniLM-L6-v2  →  dim=384
    """
    from sentence_transformers import SentenceTransformer

    print(f'  Loading local model: {EMBED_MODEL}')
    model  = SentenceTransformer(EMBED_MODEL)
    texts  = [c['text'] for c in chunks]

    print(f'  Encoding {len(texts)} chunks...')
    vecs = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vecs.astype(np.float32)


def embed_chunks_openai(chunks, batch_size=50):
    """
    Embed using OpenAI API (requires credits).
    Model: text-embedding-3-small  →  dim=1536
    """
    from openai import OpenAI
    import os

    client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
    texts  = [c['text'] for c in chunks]
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        print(f'  Embedding batch {i//batch_size + 1} / '
              f'{(len(texts) + batch_size - 1) // batch_size} '
              f'({len(batch)} chunks)...')
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=batch,
        )
        vecs = [r.embedding for r in response.data]
        all_embeddings.extend(vecs)

    return np.array(all_embeddings, dtype=np.float32)


def embed_chunks(chunks):
    if EMBED_BACKEND == 'local':
        return embed_chunks_local(chunks)
    else:
        return embed_chunks_openai(chunks)


# ── Build index ───────────────────────────────────────────────────────────────

def build_index():
    print('\n' + '='*60)
    print('  RAG Knowledge Base — Build Index')
    print(f'  Backend : {EMBED_BACKEND}  |  Model : {EMBED_MODEL}')
    print('='*60)

    # ── Collect documents ─────────────────────────────────────────
    all_chunks = []
    doc_files  = [
        f for f in os.listdir(DOCS_DIR)
        if f.endswith(('.pdf', '.txt', '.md'))
           and not f.startswith('.')
    ]

    print(f'\n  Documents found: {len(doc_files)}')
    for fname in doc_files:
        path = os.path.join(DOCS_DIR, fname)
        print(f'\n  Processing: {fname}')
        text = extract_document(path)
        if not text:
            print(f'    ⚠ No text extracted — skipping')
            continue
        print(f'    Extracted : {len(text)} characters')
        chunks = chunk_text(text, source_name=fname)
        print(f'    Chunks    : {len(chunks)}')
        all_chunks.extend(chunks)

    print(f'\n  Total chunks: {len(all_chunks)}')

    if not all_chunks:
        print('  ⚠ No chunks to embed — aborting.')
        return

    # ── Embed ─────────────────────────────────────────────────────
    print(f'\n  Embedding {len(all_chunks)} chunks...')
    embeddings = embed_chunks(all_chunks)
    print(f'  Embedding shape: {embeddings.shape}')

    # ── Build FAISS index (cosine similarity) ─────────────────────
    faiss.normalize_L2(embeddings)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print(f'\n  FAISS index: {index.ntotal} vectors  dim={dim}')

    # ── Save ──────────────────────────────────────────────────────
    index_path  = os.path.join(INDEX_DIR, 'index.faiss')
    chunks_path = os.path.join(INDEX_DIR, 'chunks.pkl')
    meta_path   = os.path.join(INDEX_DIR, 'meta.json')

    faiss.write_index(index, index_path)
    with open(chunks_path, 'wb') as f:
        pickle.dump(all_chunks, f)

    meta = {
        'n_chunks'    : len(all_chunks),
        'dim'         : dim,
        'embed_backend': EMBED_BACKEND,
        'model'       : EMBED_MODEL,
        'chunk_size'  : CHUNK_SIZE,
        'overlap'     : OVERLAP,
        'documents'   : doc_files,
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'\n  Saved:')
    print(f'    {index_path}')
    print(f'    {chunks_path}')
    print(f'    {meta_path}')
    print(f'\n  ✓ Index built successfully.')
    print('='*60)


if __name__ == '__main__':
    build_index()