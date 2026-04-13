"""
rag_answer.py — Sprint 2 + Sprint 3: Retrieval & Grounded Answer
================================================================
Sprint 2 (60 phút): Baseline RAG
  - Dense retrieval từ ChromaDB
  - Grounded answer function với prompt ép citation
  - Trả lời được ít nhất 3 câu hỏi mẫu, output có source

Sprint 3 (60 phút): Tuning tối thiểu
  - Hybrid retrieval (dense + BM25 với Reciprocal Rank Fusion)
  - Cross-encoder rerank
  - Query transformation (expansion / decomposition / HyDE)
  - Bảng so sánh baseline vs variant

Definition of Done Sprint 2:
  ✓ rag_answer("SLA ticket P1?") trả về câu trả lời có citation
  ✓ rag_answer("Câu hỏi không có trong docs") trả về "Không đủ dữ liệu"

Definition of Done Sprint 3:
  ✓ Có ít nhất 1 variant (hybrid / rerank / query transform) chạy được
  ✓ Giải thích được tại sao chọn biến đó để tune
"""

import os
import json
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from functools import lru_cache
from rank_bm25 import BM25Okapi

from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# CẤU HÌNH
# =============================================================================

TOP_K_SEARCH = 10    # Số chunk lấy từ vector store trước rerank (search rộng)
TOP_K_SELECT = 3     # Số chunk gửi vào prompt sau rerank/select

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")

# Ngưỡng score tối thiểu để coi chunk là relevant
MIN_SCORE_THRESHOLD = float(os.getenv("MIN_SCORE_THRESHOLD", "0.6"))

# Rerank model (cross-encoder)
RERANK_MODEL = os.getenv(
    "RERANK_MODEL", "jinaai/jina-reranker-v2-base-multilingual"
)

# BM25 hằng số RRF
RRF_K = 60


# =============================================================================
# HELPER: Load ChromaDB collection (cached)
# =============================================================================

@lru_cache(maxsize=1)
def _get_collection():
    """
    Trả về ChromaDB collection đã kết nối.
    Cache để tránh tạo lại client mỗi lần gọi.
    """
    import chromadb
    from index import CHROMA_DB_DIR  # noqa: PLC0415

    def ensure_index_ready() -> None:
        import index  # noqa: PLC0415

        if index.embedding_model is None:
            index.initialize_model()

        embedding_model = index.embedding_model
        current_dim = getattr(embedding_model, "get_sentence_embedding_dimension", lambda: None)()
        if current_dim is None:
            current_dim = len(embedding_model.encode("dim_check"))

        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        try:
            collection = client.get_collection("rag_lab")
            if collection.count() == 0:
                index.build_index(reset_collection=True)
                return

            sample = collection.get(limit=1, include=["embeddings"])
            sample_emb = (sample.get("embeddings") or [[None]])[0][0]
            stored_dim = len(sample_emb) if sample_emb is not None else None
            if stored_dim != current_dim:
                index.build_index(reset_collection=True)
        except Exception:
            index.build_index(reset_collection=True)

    ensure_index_ready()

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return client.get_collection("rag_lab")


def _load_all_chunks() -> List[Dict[str, Any]]:
    """
    Load toàn bộ chunks từ ChromaDB (dùng cho BM25).
    Trả về list dict với "text" và "metadata".
    """
    collection = _get_collection()
    results = collection.get(include=["documents", "metadatas"])
    chunks = []
    for doc, meta, chunk_id in zip(
        results["documents"], results["metadatas"], results["ids"]
    ):
        chunks.append({"id": chunk_id, "text": doc, "metadata": meta})
    return chunks


# =============================================================================
# RETRIEVAL — DENSE (Vector Search)
# =============================================================================

def retrieve_dense(query: str, top_k: int = TOP_K_SEARCH) -> List[Dict[str, Any]]:
    """
    Dense retrieval: tìm kiếm theo embedding similarity trong ChromaDB.

    Args:
        query: Câu hỏi của người dùng
        top_k: Số chunk tối đa trả về

    Returns:
        List các dict với "text", "metadata", "score", "id"
    """
    from index import get_embedding  # noqa: PLC0415

    collection = _get_collection()
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist, chunk_id in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
        results["ids"][0],
    ):
        # ChromaDB cosine distance: distance = 1 - similarity
        score = max(0.0, 1.0 - dist)
        chunks.append({
            "id": chunk_id,
            "text": doc,
            "metadata": meta,
            "score": score,
        })

    return chunks


# =============================================================================
# RETRIEVAL — SPARSE / BM25 (Keyword Search)
# =============================================================================

@lru_cache(maxsize=1)
def _build_bm25_index():
    """
    Xây dựng BM25 index từ toàn bộ chunks trong ChromaDB.
    Cache để tránh rebuild mỗi lần gọi.
    Trả về (bm25_instance, all_chunks).
    """
    # from rank_bm25 import BM25Okapi  # noqa: PLC0415

    all_chunks = _load_all_chunks()
    # Tokenize đơn giản: lowercase, split, giữ cả tiếng Việt
    tokenized_corpus = [
        re.sub(r"[^\w\s]", " ", chunk["text"].lower()).split()
        for chunk in all_chunks
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, all_chunks


def retrieve_sparse(query: str, top_k: int = TOP_K_SEARCH) -> List[Dict[str, Any]]:
    """
    Sparse retrieval: BM25Okapi keyword search.

    Mạnh ở: exact term, mã lỗi, tên riêng ("ERR-403", "P1", "refund").
    Yếu ở: paraphrase và đồng nghĩa.

    Cài đặt: pip install rank-bm25
    """
    bm25, all_chunks = _build_bm25_index()
    tokenized_query = re.sub(r"[^\w\s]", " ", query.lower()).split()
    scores = bm25.get_scores(tokenized_query)

    # Lấy top_k chỉ số có score cao nhất
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    # Normalize score về [0, 1] bằng max trong batch
    max_score = scores[top_indices[0]] if top_indices else 1.0
    max_score = max(max_score, 1e-9)

    results = []
    for idx in top_indices:
        chunk = all_chunks[idx]
        results.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "score": float(scores[idx]) / max_score,  # normalized
            "_raw_bm25": float(scores[idx]),
        })

    return results


# =============================================================================
# RETRIEVAL — HYBRID (Dense + Sparse với Reciprocal Rank Fusion)
# =============================================================================

def retrieve_hybrid(
    query: str,
    top_k: int = TOP_K_SEARCH,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval: kết hợp dense và sparse bằng Reciprocal Rank Fusion (RRF).

    RRF_score(doc) = dense_weight * 1/(RRF_K + dense_rank)
                   + sparse_weight * 1/(RRF_K + sparse_rank)

    Mạnh ở: vừa giữ ngữ nghĩa (dense), vừa bắt được keyword chính xác (sparse).
    """
    dense_results = retrieve_dense(query, top_k=top_k)
    sparse_results = retrieve_sparse(query, top_k=top_k)

    # Map id → chunk object (dense làm gốc)
    chunk_map: Dict[str, Dict[str, Any]] = {}
    for chunk in dense_results + sparse_results:
        cid = chunk["id"]
        if cid not in chunk_map:
            chunk_map[cid] = chunk

    # Tính rank cho từng list
    dense_rank: Dict[str, int] = {c["id"]: r + 1 for r, c in enumerate(dense_results)}
    sparse_rank: Dict[str, int] = {c["id"]: r + 1 for r, c in enumerate(sparse_results)}

    # Tính RRF score
    rrf_scores: Dict[str, float] = {}
    for cid in chunk_map:
        dr = dense_rank.get(cid, top_k + 1)   # chưa có trong dense → rank thấp
        sr = sparse_rank.get(cid, top_k + 1)
        rrf_scores[cid] = (
            dense_weight * (1.0 / (RRF_K + dr))
            + sparse_weight * (1.0 / (RRF_K + sr))
        )

    # Sort và annotate
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)[:top_k]

    # Normalize RRF score về [0,1]
    max_rrf = rrf_scores[sorted_ids[0]] if sorted_ids else 1.0

    results = []
    for cid in sorted_ids:
        chunk = chunk_map[cid].copy()
        chunk["score"] = rrf_scores[cid] / max_rrf
        chunk["_rrf_raw"] = rrf_scores[cid]
        results.append(chunk)

    return results


# =============================================================================
# RERANK — Cross-Encoder
# =============================================================================

@lru_cache(maxsize=1)
def _load_cross_encoder():
    """Load cross-encoder model (cached)."""
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    # Lấy config từ env
    trust_remote_code = os.getenv("HF_TRUST_REMOTE_CODE", "0") == "1"
    
    print(f"[rerank] Loading cross-encoder: {RERANK_MODEL}")
    try:
        # Thêm trust_remote_code để hỗ trợ các model mới như Jina V3
        return CrossEncoder(RERANK_MODEL, trust_remote_code=trust_remote_code)
    except Exception as e:
        print(f"[rerank] Lỗi khi load model {RERANK_MODEL}: {e}")
        print("[rerank] Fallback về model mặc định: cross-encoder/ms-marco-MiniLM-L-6-v2")
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = TOP_K_SELECT,
) -> List[Dict[str, Any]]:
    """
    Rerank candidates bằng cross-encoder.

    Cross-encoder chấm lại relevance của từng (query, chunk) pair
    chính xác hơn bi-encoder nhưng chậm hơn → chỉ dùng trên top-K nhỏ.

    Cài đặt: pip install sentence-transformers
    Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (multilingual support tốt)
    """
    if not candidates:
        return []

    cross_encoder = _load_cross_encoder()
    pairs = [[query, chunk["text"]] for chunk in candidates]
    scores = cross_encoder.predict(pairs)

    # Annotate và sort
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    results = []
    for chunk, ce_score in ranked[:top_k]:
        chunk = chunk.copy()
        chunk["_dense_score"] = chunk.get("score", 0.0)
        chunk["score"] = float(ce_score)          # overwrite với cross-encoder score
        chunk["_reranked"] = True
        results.append(chunk)

    return results


# =============================================================================
# QUERY TRANSFORMATION
# =============================================================================

def transform_query(query: str, strategy: str = "expansion") -> List[str]:
    """
    Biến đổi query để tăng recall trước khi retrieve.

    Strategies:
      - "expansion":     sinh 2-3 cách hỏi khác, thêm alias/tên cũ
      - "decomposition": tách query phức thành 2-3 sub-queries
      - "hyde":          sinh câu trả lời giả (Hypothetical Document Embedding)
                         để embed thay query gốc

    Returns:
        List[str] — danh sách queries để retrieve riêng rồi merge.
        Với "hyde": [hypothetical_answer]  (embed answer thay query)
    """
    PROMPTS = {
        "expansion": (
            "Bạn là hệ thống cải thiện truy vấn tìm kiếm.\n"
            "Hãy sinh ra 2 cách diễn đạt khác cho câu hỏi sau, "
            "bao gồm cả tên gọi thay thế hoặc alias có thể có trong tài liệu nội bộ.\n"
            "Trả về JSON array of strings, KHÔNG có giải thích.\n\n"
            f'Query gốc: "{query}"\n\n'
            "Output (JSON array):"
        ),
        "decomposition": (
            "Bạn là hệ thống phân tích câu hỏi phức tạp.\n"
            "Hãy tách câu hỏi sau thành 2-3 sub-questions độc lập, đơn giản hơn.\n"
            "Trả về JSON array of strings, KHÔNG có giải thích.\n\n"
            f'Query phức: "{query}"\n\n'
            "Output (JSON array):"
        ),
        "hyde": (
            "Hãy viết một đoạn văn ngắn (2-3 câu) như thể đây là đoạn trong "
            "tài liệu nội bộ của công ty, trả lời trực tiếp câu hỏi bên dưới.\n"
            "Không cần chính xác — chỉ cần nghe giống tài liệu nội bộ.\n\n"
            f'Câu hỏi: "{query}"\n\n'
            "Đoạn văn giả:"
        ),
    }

    if strategy not in PROMPTS:
        raise ValueError(f"strategy phải là 'expansion', 'decomposition', hoặc 'hyde'. Nhận: {strategy}")

    raw = call_llm(PROMPTS[strategy], temperature=0.3, max_tokens=256)

    if strategy == "hyde":
        # HyDE: embed đoạn văn giả thay vì query gốc
        return [raw.strip()]

    # expansion / decomposition: parse JSON array
    try:
        # Bóc JSON ra khỏi markdown fence nếu có
        json_str = re.search(r"\[.*\]", raw, re.DOTALL)
        if json_str:
            variants = json.loads(json_str.group())
        else:
            variants = json.loads(raw.strip())

        if not isinstance(variants, list):
            raise ValueError("Không phải list")

        # Luôn giữ query gốc
        all_queries = [query] + [str(v) for v in variants if v and str(v) != query]
        return all_queries[:4]  # Tối đa 4 queries

    except (json.JSONDecodeError, ValueError):
        # Fallback: split theo dòng
        lines = [line.strip("- •123456789.").strip() for line in raw.splitlines()]
        variants = [l for l in lines if l and l != query]
        return [query] + variants[:3]


def retrieve_with_transform(
    query: str,
    strategy: str = "expansion",
    top_k: int = TOP_K_SEARCH,
    retrieval_fn=None,
) -> List[Dict[str, Any]]:
    """
    Retrieve sau khi transform query, merge kết quả theo RRF.

    Args:
        strategy: "expansion" | "decomposition" | "hyde"
        retrieval_fn: hàm retrieve (mặc định retrieve_dense)
    """
    if retrieval_fn is None:
        retrieval_fn = retrieve_dense

    queries = transform_query(query, strategy=strategy)
    print(f"[transform_query/{strategy}] Queries: {queries}")

    # Collect results từng query
    all_results: List[List[Dict[str, Any]]] = []
    for q in queries:
        try:
            results = retrieval_fn(q, top_k=top_k)
            all_results.append(results)
        except Exception as e:
            print(f"  Lỗi retrieve cho '{q}': {e}")

    if not all_results:
        return []

    # Merge bằng RRF (equal weight cho mỗi query)
    chunk_map: Dict[str, Dict[str, Any]] = {}
    rank_lists: List[Dict[str, int]] = []

    for result_list in all_results:
        rank_dict: Dict[str, int] = {}
        for r, chunk in enumerate(result_list):
            cid = chunk["id"]
            if cid not in chunk_map:
                chunk_map[cid] = chunk
            rank_dict[cid] = r + 1
        rank_lists.append(rank_dict)

    rrf_scores: Dict[str, float] = {}
    weight = 1.0 / len(rank_lists)
    for cid in chunk_map:
        score = 0.0
        for rank_dict in rank_lists:
            r = rank_dict.get(cid, top_k + 1)
            score += weight * (1.0 / (RRF_K + r))
        rrf_scores[cid] = score

    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    max_rrf = rrf_scores[sorted_ids[0]] if sorted_ids else 1.0

    merged = []
    for cid in sorted_ids:
        chunk = chunk_map[cid].copy()
        chunk["score"] = rrf_scores[cid] / max_rrf
        merged.append(chunk)

    return merged


# =============================================================================
# GENERATION — Helpers
# =============================================================================

def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """
    Đóng gói chunks thành context block cho prompt.
    Format: [N] source | section | score=X.XX\\n<text>
    """
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source   = meta.get("source", "unknown")
        section  = meta.get("section", "")
        eff_date = meta.get("effective_date", "")
        score    = chunk.get("score", 0.0)
        text     = chunk.get("text", "")

        header_parts = [f"[{i}] {source}"]
        if section:
            header_parts.append(section)
        if eff_date and eff_date != "unknown":
            header_parts.append(f"eff={eff_date}")
        if score > 0:
            header_parts.append(f"score={score:.2f}")

        parts.append(" | ".join(header_parts) + "\n" + text)

    return "\n\n---\n\n".join(parts)


def build_grounded_prompt(query: str, context_block: str) -> str:
    """
    Prompt với 4 quy tắc: evidence-only, abstain, citation, short & clear.

    Dùng tiếng Anh cho system instruction (mạnh hơn với đa số LLM),
    câu trả lời theo ngôn ngữ của query (Respond in the same language).
    """
    return f"""You are a friendly and helpful internal knowledge assistant. Your job is to answer questions using only the provided context snippets.

## CORE RULES

1. **EVIDENCE ONLY**
   - Every claim must come directly from the context snippets below.
   - Never use outside knowledge, assumptions, or inference beyond what is explicitly stated.
   - If a fact is implied but not stated, treat it as absent.

2. **WHEN CONTEXT IS INSUFFICIENT — be honest but helpful**

   Case A — Context has NO relevant information at all:
   → Acknowledge naturally, suggest next steps. Example tone:
   "Mình không tìm thấy thông tin về [topic] trong tài liệu hiện có.
   Bạn có thể liên hệ [relevant team] để được hỗ trợ thêm nhé!"

   Case B — Context has PARTIAL information (answers part of the question):
   → Answer what you can, then clearly flag the gap. Example tone:
   "Theo tài liệu, [answer the known part] [citation].
   Tuy nhiên, tài liệu không đề cập đến [specific missing aspect] —
   bạn có thể hỏi thêm [relevant team] để xác nhận nhé."

   ⚠️ Never invent facts to fill gaps. Never say "possibly" or "I think".

3. **MANDATORY CITATIONS**
   - After every factual claim, cite the source: [1], [2], or [1][3] for multiple.
   - Never write a factual sentence without a citation.
   - Do not cite when acknowledging missing information.

4. **FORMAT & TONE**
   - Warm, professional tone — like a knowledgeable colleague, not a robot.
   - Use "Mình" / "Bạn" for Vietnamese questions to feel natural.
   - Use bullet points ONLY when listing 3 or more distinct items.
   - Maximum 150 words. No filler openers like "Dựa trên tài liệu...".

5. **LANGUAGE**
   - Match the language of the question exactly.

---
## QUESTION
{query}

---
## CONTEXT SNIPPETS
{context_block}

---
## ANSWER (start immediately, no preamble):"""


def call_llm(
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    """
    Gọi LLM để sinh câu trả lời.
    Ưu tiên: Anthropic Claude → OpenAI → Gemini (theo biến môi trường có sẵn).

    Temperature=0 để output ổn định cho evaluation.
    """
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key    = os.getenv("OPENAI_API_KEY")
    google_key    = os.getenv("GOOGLE_API_KEY")

    # ── Anthropic ──────────────────────────────────────────────────────────
    if anthropic_key:
        import anthropic  # noqa: PLC0415

        client = anthropic.Anthropic(api_key=anthropic_key)
        model = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
        message = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    # ── OpenAI ─────────────────────────────────────────────────────────────
    if openai_key:
        from openai import OpenAI  # noqa: PLC0415

        client = OpenAI(api_key=openai_key)
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    # ── Google Gemini ──────────────────────────────────────────────────────
    if google_key:
        import google.generativeai as genai  # noqa: PLC0415

        genai.configure(api_key=google_key)
        model = genai.GenerativeModel(
            os.getenv("LLM_MODEL", "gemini-1.5-flash"),
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        response = model.generate_content(prompt)
        return response.text

    raise EnvironmentError(
        "Không tìm thấy API key nào.\n"
        "Hãy set ít nhất một trong: ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY"
    )


# =============================================================================
# PIPELINE CHÍNH: rag_answer()
# =============================================================================

def rag_answer(
    query: str,
    retrieval_mode: str = "dense",
    top_k_search: int = TOP_K_SEARCH,
    top_k_select: int = TOP_K_SELECT,
    use_rerank: bool = False,
    query_transform: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Pipeline RAG hoàn chỉnh: query → [transform] → retrieve → [rerank] → generate.

    Args:
        query:            Câu hỏi
        retrieval_mode:   "dense" | "sparse" | "hybrid"
        top_k_search:     Số chunk lấy từ vector store
        top_k_select:     Số chunk đưa vào prompt (sau rerank)
        use_rerank:       Có dùng cross-encoder rerank không
        query_transform:  None | "expansion" | "decomposition" | "hyde"
        verbose:          In debug info

    Returns:
        {
          "answer":      str,
          "sources":     List[str],
          "chunks_used": List[dict],
          "query":       str,
          "config":      dict,
          "latency_ms":  float,
        }
    """
    t0 = time.perf_counter()

    config = {
        "retrieval_mode": retrieval_mode,
        "top_k_search": top_k_search,
        "top_k_select": top_k_select,
        "use_rerank": use_rerank,
        "query_transform": query_transform,
    }

    # ── Bước 1: Chọn retrieval function ──────────────────────────────────────
    retrieval_fn = {
        "dense":  retrieve_dense,
        "sparse": retrieve_sparse,
        "hybrid": retrieve_hybrid,
    }.get(retrieval_mode)

    if retrieval_fn is None:
        raise ValueError(
            f"retrieval_mode không hợp lệ: '{retrieval_mode}'. "
            "Chọn 'dense', 'sparse', hoặc 'hybrid'."
        )

    # ── Bước 2: Retrieve (với hoặc không có query transformation) ────────────
    if query_transform:
        candidates = retrieve_with_transform(
            query,
            strategy=query_transform,
            top_k=top_k_search,
            retrieval_fn=retrieval_fn,
        )
    else:
        candidates = retrieval_fn(query, top_k=top_k_search)

    if verbose:
        print(f"\n[RAG] Query: {query!r}")
        print(f"[RAG] Retrieved {len(candidates)} candidates (mode={retrieval_mode}, transform={query_transform})")
        for i, c in enumerate(candidates[:5]):
            print(f"  [{i+1}] score={c.get('score', 0):.3f} | {c['metadata'].get('source', '?')} | {c['metadata'].get('section', '')[:40]}")

    # ── Bước 3: Rerank hoặc truncate ─────────────────────────────────────────
    if use_rerank and candidates:
        selected = rerank(query, candidates, top_k=top_k_select)
    else:
        # Lọc chunk dưới ngưỡng score
        filtered = [c for c in candidates if c.get("score", 0) >= MIN_SCORE_THRESHOLD]
        selected = (filtered or candidates)[:top_k_select]

    if verbose:
        print(f"[RAG] Selected {len(selected)} chunks after {'rerank' if use_rerank else 'filter'}")

    # ── Bước 4: Build context + prompt ───────────────────────────────────────
    context_block = build_context_block(selected)
    prompt = build_grounded_prompt(query, context_block)

    if verbose:
        print(f"\n[RAG] Prompt (first 600 chars):\n{prompt[:600]}...\n")

    # ── Bước 5: Generate ─────────────────────────────────────────────────────
    answer = call_llm(prompt)

    # ── Bước 6: Pack output ──────────────────────────────────────────────────
    sources = list({
        c["metadata"].get("source", "unknown")
        for c in selected
    })

    latency_ms = (time.perf_counter() - t0) * 1000

    return {
        "query":       query,
        "answer":      answer,
        "sources":     sources,
        "chunks_used": selected,
        "config":      config,
        "latency_ms":  round(latency_ms, 1),
    }


# =============================================================================
# SPRINT 3: SO SÁNH BASELINE vs VARIANT
# =============================================================================

def _run_one(label: str, **kwargs) -> Dict[str, Any]:
    """Chạy một variant và trả về result kèm label."""
    try:
        result = rag_answer(**kwargs)
        result["_label"] = label
        return result
    except Exception as e:
        return {"_label": label, "answer": f"[ERROR] {e}", "sources": [], "latency_ms": 0}


def compare_retrieval_strategies(
    queries: List[str],
    variants: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    So sánh nhiều variants trên một tập queries, in bảng kết quả.

    A/B Rule: mỗi variant chỉ đổi MỘT tham số so với baseline.

    Args:
        queries:  List câu hỏi để test
        variants: List config dict; mỗi dict gồm "label" + rag_answer kwargs.
                  Mặc định so sánh 4 variants chuẩn.
    """
    if variants is None:
        variants = [
            {"label": "Baseline (dense)",      "retrieval_mode": "dense",  "use_rerank": False},
            {"label": "Hybrid RRF",             "retrieval_mode": "hybrid", "use_rerank": True},
            {"label": "Dense + Rerank",         "retrieval_mode": "dense",  "use_rerank": False},
            {"label": "Dense + Expansion",      "retrieval_mode": "dense",  "use_rerank": False, "query_transform": "expansion"},
        ]

    col_w = 28  # độ rộng cột answer

    print("\n" + "=" * 80)
    print("Sprint 3 — Retrieval Strategy Comparison")
    print("=" * 80)

    for query in queries:
        print(f"\n📌 Query: {query!r}")
        print("-" * 80)
        print(f"{'Variant':<30} {'Answer (60 chars)':<62} {'Latency':>8}")
        print("-" * 80)

        for v in variants:
            cfg = {k: v[k] for k in v if k != "label"}
            result = _run_one(v["label"], query=query, verbose=False, **cfg)
            ans_preview = result["answer"].replace("\n", " ")[:60]
            print(f"{v['label']:<30} {ans_preview:<62} {result['latency_ms']:>6.0f}ms")

    print("\n" + "=" * 80)
    print("Hướng dẫn phân tích:")
    print("  - Hybrid RRF tốt hơn khi query có exact keyword (mã lỗi, tên riêng)")
    print("  - Dense + Rerank tốt hơn khi dense trả nhiều noise")
    print("  - Expansion tốt hơn khi query dùng alias/tên cũ")
    print("  - A/B Rule: chỉ đổi 1 biến mỗi lần để kết luận có giá trị")


# =============================================================================
# MAIN — Demo và Test
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Sprint 2 + 3: RAG Answer Pipeline (Evaluation Mode)")
    print("=" * 60)
    # _load_cross_encoder()
    # ── Load test questions ───────────────────────────────────────────────────
    TEST_QUESTIONS_FILE = os.path.join(os.path.dirname(__file__), "data", "test_questions.json")
    if not os.path.exists(TEST_QUESTIONS_FILE):
        print(f"[Error] Không tìm thấy file test: {TEST_QUESTIONS_FILE}")
        exit(1)
    
    with open(TEST_QUESTIONS_FILE, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    print(f"Loaded {len(test_cases)} test cases from {TEST_QUESTIONS_FILE}")

    # ── Sprint 2: Baseline Dense ──────────────────────────────────────────────
    print("\n--- Sprint 2: Baseline (Dense + Grounded Answer) ---\n")
    for test_case in test_cases:
        query = test_case["question"]
        expected_answer = test_case["expected_answer"]
        expected_sources = test_case["expected_sources"]

        print(f"{'─'*60}")
        print(f"ID: {test_case['id']} | Category: {test_case['category']} | Difficulty: {test_case['difficulty']}")
        print(f"Q: {query}")
        print(f"Expected: {expected_answer[:100]}...")
        
        try:
            # verbose=False để output gọn hơn khi test nhiều câu
            result = rag_answer(query, retrieval_mode="dense", verbose=False)
            print(f"A: {result['answer']}")
            print(f"   Actual Sources   : {result['sources']}")
            print(f"   Expected Sources : {expected_sources}")
            print(f"   Latency          : {result['latency_ms']} ms")
        except EnvironmentError as e:
            print(f"[Config Error] {e}")
            break
        except Exception as e:
            print(f"[Error] {e}")

    # ── Sprint 3: So sánh variants ────────────────────────────────────────────
    print("\n\n--- Sprint 3: Strategy Comparison ---")
    compare_retrieval_strategies(
        queries=[tc["question"] for tc in test_cases[:3]], # Test 3 câu đầu để demo
    )

    print("\n\nChecklist Sprint 2:")
    print("  ✓ retrieve_dense()   — ChromaDB semantic search")
    print("  ✓ call_llm()         — Auto-detect Anthropic / OpenAI / Gemini")
    print("  ✓ rag_answer()       — Full pipeline với citation + abstain")
    print("\nChecklist Sprint 3:")
    print("  ✓ retrieve_sparse()  — BM25Okapi keyword search")
    print("  ✓ retrieve_hybrid()  — Dense + Sparse với RRF")
    print("  ✓ rerank()           — Cross-encoder rerank")
    print("  ✓ transform_query()  — Expansion / Decomposition / HyDE")
    print("  ✓ compare_retrieval_strategies() — Bảng A/B comparison")
