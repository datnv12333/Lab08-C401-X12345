"""
index.py — Sprint 1: Build RAG Index
====================================
Mục tiêu Sprint 1 (60 phút):
  - Đọc và preprocess tài liệu từ data/docs/
  - Chunk tài liệu theo cấu trúc tự nhiên (heading/section)
  - Gắn metadata: source, section, department, effective_date, access
  - Embed và lưu vào vector store (ChromaDB)

Definition of Done Sprint 1:
  ✓ Script chạy được và index đủ docs
  ✓ Có ít nhất 3 metadata fields hữu ích cho retrieval
  ✓ Có thể kiểm tra chunk bằng list_chunks()
"""

import os
import re
import inspect
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import torch
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


def configure_hf_auth() -> None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        print("HF_TOKEN detected: authenticated Hugging Face downloads enabled.")
    else:
        print("HF_TOKEN not set; Hugging Face downloads may be rate-limited.")


configure_hf_auth()

# =============================================================================
# CẤU HÌNH
# =============================================================================

DOCS_DIR = Path(__file__).parent / "data" / "docs"
CHROMA_DB_DIR = Path(__file__).parent / "chroma_db"

CHUNK_SIZE = 400       # tokens (ước lượng bằng số ký tự / 4)
CHUNK_OVERLAP = 80     # tokens overlap giữa các chunk

# Global model và device — được khởi tạo trong __main__ hoặc initialize_model()
device: str = "cpu"
embedding_model: SentenceTransformer = None  # type: ignore


class JinaV5Embedder:
    def __init__(
        self,
        model_name: str,
        device: str,
        dtype: torch.dtype,
        cache_folder: str,
        max_seq_length: int,
        default_task: str = "retrieval",
        revision: Optional[str] = None,
    ) -> None:
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.cache_folder = cache_folder
        self.max_seq_length = max_seq_length
        self.default_task = default_task
        self.revision = revision

        self.config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=cache_folder,
            revision=revision,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            config=self.config,
            trust_remote_code=True,
            cache_dir=cache_folder,
            dtype=dtype,
            revision=revision,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=cache_folder,
            revision=revision,
        )
        self.model.to(device)

    def get_sentence_embedding_dimension(self) -> int:
        return int(getattr(self.config, "hidden_size", 0) or 0)

    def encode(
        self,
        sentences: Union[str, List[str]],
        show_progress_bar: bool = False,
        convert_to_tensor: bool = False,
        normalize_embeddings: bool = False,
        device: Optional[str] = None,
        precision: str = "float32",
        **kwargs,
    ):
        del show_progress_bar, precision, kwargs

        if isinstance(sentences, str):
            texts = [sentences]
            single = True
        else:
            texts = sentences
            single = False

        max_len = self.max_seq_length
        batch = self.tokenizer(
            texts,
            max_length=max_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        target_device = device or self.device
        batch = {k: v.to(target_device) for k, v in batch.items() if torch.is_tensor(v)}

        if hasattr(self.model, "set_adapter"):
            try:
                self.model.set_adapter(self.default_task)
            except Exception:
                pass

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**batch)
            hidden = outputs.last_hidden_state
            mask = batch.get("attention_mask")
            if mask is None:
                pooled = hidden[:, -1]
            else:
                sequence_lengths = mask.sum(dim=1) - 1
                pooled = hidden[
                    torch.arange(hidden.shape[0], device=hidden.device),
                    sequence_lengths,
                ]
            if normalize_embeddings:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)

        if convert_to_tensor:
            return pooled[0] if single else pooled

        out = pooled.cpu().numpy()
        return out[0] if single else out


# =============================================================================
# STEP 0: KHỞI TẠO MODEL
# =============================================================================

def initialize_model() -> SentenceTransformer:
    """
    Khởi tạo SentenceTransformer và gán vào global embedding_model.
    Tự động chọn device: cuda > mps > cpu.
    """
    global device, embedding_model

    # Chọn device tốt nhất
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    default_fallback_model = "paraphrase-multilingual-MiniLM-L12-v2"
    fallback_model_name = os.getenv("EMBEDDING_MODEL_FALLBACK", default_fallback_model)
    model_name = os.getenv("EMBEDDING_MODEL", fallback_model_name)

    # bfloat16 không được hỗ trợ trên CPU/MPS một cách nhất quán → dùng float32
    dtype = torch.float32 if device in ("cpu", "mps") else torch.bfloat16

    trust_remote_code = os.getenv("HF_TRUST_REMOTE_CODE", "0").strip().lower() in {"1", "true", "yes"}

    max_length = int(os.getenv("EMBEDDING_MODEL_MAX_LENGTH", "1024"))
    processor_kwargs = {"padding_side": "left", "model_max_length": max_length}

    init_params = inspect.signature(SentenceTransformer.__init__).parameters
    processor_arg_name = "processor_kwargs" if "processor_kwargs" in init_params else "tokenizer_kwargs"
    extra_kwargs = {processor_arg_name: processor_kwargs}

    def load_sentence_transformer(name: str) -> SentenceTransformer:
        return SentenceTransformer(
            name,
            device=device,
            model_kwargs={
                "dtype": dtype,
            },
            **extra_kwargs,
            cache_folder="./model_cache",
            trust_remote_code=trust_remote_code,
            backend="torch",
        )

    loaded_model_name = model_name
    if model_name == "jinaai/jina-embeddings-v5-text-small" and trust_remote_code:
        revision = os.getenv("EMBEDDING_MODEL_REVISION")
        embedding_model = JinaV5Embedder(
            model_name=model_name,
            device=device,
            dtype=dtype,
            cache_folder="./model_cache",
            max_seq_length=max_length,
            revision=revision,
        )  # type: ignore
    else:
        try:
            embedding_model = load_sentence_transformer(model_name)
        except (ModuleNotFoundError, TypeError) as e:
            err = str(e)
            is_custom = "custom_st" in err or "multiple values for keyword argument 'trust_remote_code'" in err
            if is_custom and model_name != fallback_model_name:
                print(
                    f"Embedding model '{model_name}' requires custom code (try HF_TRUST_REMOTE_CODE=1); falling back to '{fallback_model_name}'."
                )
                loaded_model_name = fallback_model_name
                embedding_model = load_sentence_transformer(fallback_model_name)
            else:
                raise

    print(f"Loaded embedding model: {loaded_model_name}")
    return embedding_model


# =============================================================================
# STEP 1: PREPROCESS
# Làm sạch text trước khi chunk và embed
# =============================================================================

def preprocess_document(raw_text: str, filepath: str) -> Dict[str, Any]:
    """
    Preprocess một tài liệu: extract metadata từ header và làm sạch nội dung.

    Header được nhận dạng theo pattern "Key: Value" ở đầu file.
    Kết thúc header khi gặp dòng "===" (section heading đầu tiên)
    hoặc một dòng không phải Key: Value và không trống.

    Returns:
        {
            "text": str,         # nội dung đã clean
            "metadata": {
                "source": str,
                "section": str,
                "department": str,
                "effective_date": str,
                "access": str,
            }
        }
    """
    lines = raw_text.strip().split("\n")

    metadata: Dict[str, str] = {
        "source": filepath,
        "section": "",
        "department": "unknown",
        "effective_date": "unknown",
        "access": "internal",
    }

    content_lines: List[str] = []
    header_done = False

    # Regex nhận dạng mọi dạng "Key: Value"
    header_pattern = re.compile(
        r"^(Source|Department|Effective Date|Access)\s*:\s*(.+)$", re.IGNORECASE
    )

    for line in lines:
        if header_done:
            content_lines.append(line)
            continue

        m = header_pattern.match(line)
        if m:
            key = m.group(1).strip().lower().replace(" ", "_")  # "effective_date"
            val = m.group(2).strip()
            if key in metadata:
                metadata[key] = val
            continue

        if re.match(r"^===", line):
            # Gặp section heading đầu tiên → kết thúc header
            header_done = True
            content_lines.append(line)
            continue

        # Bỏ qua dòng trống và dòng tên tài liệu (toàn chữ hoa)
        if line.strip() == "" or line.strip().isupper():
            continue

        # Bất kỳ dòng nào khác → coi là bắt đầu nội dung
        header_done = True
        content_lines.append(line)

    cleaned_text = "\n".join(content_lines)

    # Normalize: tối đa 2 dòng trống liên tiếp; strip khoảng trắng thừa mỗi dòng
    cleaned_text = re.sub(r"[ \t]+$", "", cleaned_text, flags=re.MULTILINE)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)
    cleaned_text = cleaned_text.strip()

    return {
        "text": cleaned_text,
        "metadata": metadata,
    }


# =============================================================================
# STEP 2: CHUNK
# Chia tài liệu thành các đoạn nhỏ theo cấu trúc tự nhiên
# =============================================================================

def chunk_document(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Chunk một tài liệu đã preprocess:
      1. Split theo heading "=== ... ===" để lấy từng section.
      2. Mỗi section được split tiếp theo paragraph nếu quá dài.
      3. Overlap: đầu mỗi chunk (trừ đầu tiên) kèm đoạn cuối chunk trước.
    """
    text = doc["text"]
    base_metadata = doc["metadata"].copy()
    chunks: List[Dict[str, Any]] = []

    # Split theo heading "=== ... ==="
    # re.split với capturing group giữ lại delimiter trong kết quả
    parts = re.split(r"(===.+?===)", text)

    current_section = "General"
    current_text = ""

    for part in parts:
        if re.match(r"===.+?===", part):
            # Flush section cũ
            if current_text.strip():
                chunks.extend(
                    _split_by_size(
                        current_text.strip(),
                        base_metadata=base_metadata,
                        section=current_section,
                    )
                )
            # Bắt đầu section mới; tên section = nội dung bên trong "==="
            current_section = part.strip("=").strip()
            current_text = ""
        else:
            current_text += part

    # Flush section cuối
    if current_text.strip():
        chunks.extend(
            _split_by_size(
                current_text.strip(),
                base_metadata=base_metadata,
                section=current_section,
            )
        )

    return chunks


def _split_by_size(
    text: str,
    base_metadata: Dict[str, Any],
    section: str,
    chunk_chars: int = CHUNK_SIZE * 4,
    overlap_chars: int = CHUNK_OVERLAP * 4,
) -> List[Dict[str, Any]]:
    """
    Split text thành các chunk theo paragraph, với overlap.

    Thuật toán:
      - Tách text thành paragraphs (ngăn cách bởi \\n\\n).
      - Gom dần từng paragraph vào buffer cho đến khi buffer > chunk_chars.
      - Khi buffer đầy: tạo chunk, lấy overlap từ cuối buffer cho chunk tiếp theo.
      - Chunk cuối: toàn bộ phần còn lại.
    """

    def make_chunk(content: str) -> Dict[str, Any]:
        return {
            "text": content.strip(),
            "metadata": {**base_metadata, "section": section},
        }

    # Nếu đủ nhỏ → trả về ngay
    if len(text) <= chunk_chars:
        return [make_chunk(text)]

    paragraphs = re.split(r"\n\n+", text)
    chunks: List[Dict[str, Any]] = []
    buffer = ""
    overlap_tail = ""          # đuôi overlap từ chunk trước

    for para in paragraphs:
        candidate = (overlap_tail + "\n\n" + buffer).strip() if overlap_tail else buffer
        candidate = (candidate + "\n\n" + para).strip() if candidate else para

        if len(candidate) > chunk_chars and buffer.strip():
            # Flush buffer trước khi thêm para này
            chunk_text = (overlap_tail + "\n\n" + buffer).strip() if overlap_tail else buffer.strip()
            chunks.append(make_chunk(chunk_text))

            # Tính overlap: lấy overlap_chars ký tự cuối của chunk vừa tạo
            overlap_tail = chunk_text[-overlap_chars:] if len(chunk_text) > overlap_chars else chunk_text

            # Buffer mới bắt đầu bằng para hiện tại
            buffer = para
        else:
            buffer = candidate

    # Flush phần còn lại
    if buffer.strip():
        chunk_text = (overlap_tail + "\n\n" + buffer).strip() if overlap_tail else buffer.strip()
        chunks.append(make_chunk(chunk_text))

    return chunks


# =============================================================================
# STEP 3: EMBED
# =============================================================================

def get_embedding(text: str) -> List[float]:
    """
    Tạo embedding vector cho một đoạn text bằng SentenceTransformer.
    Normalize L2 để dùng với cosine similarity trong ChromaDB.
    """
    if embedding_model is None:
        raise RuntimeError("embedding_model chưa được khởi tạo. Gọi initialize_model() trước.")

    vector = embedding_model.encode(
        text,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,   # L2-normalize → dot product = cosine similarity
        device=device,
        precision="float32",
    )
    return vector.tolist()


# =============================================================================
# STEP 4: BUILD INDEX
# =============================================================================

def build_index(
    docs_dir: Path = DOCS_DIR,
    db_dir: Path = CHROMA_DB_DIR,
    reset_collection: bool = True,
) -> None:
    """
    Pipeline hoàn chỉnh:
      đọc docs → preprocess → chunk → embed → upsert vào ChromaDB.
    """
    import chromadb

    print(f"\nĐang build index từ: {docs_dir}")
    db_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_dir))

    if reset_collection:
        try:
            client.delete_collection(name="rag_lab")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name="rag_lab",
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0
    doc_files = list(docs_dir.glob("*.txt"))

    if not doc_files:
        print(f"Không tìm thấy file .txt trong {docs_dir}")
        return

    for filepath in doc_files:
        print(f"\n  Processing: {filepath.name}")
        raw_text = filepath.read_text(encoding="utf-8")

        doc = preprocess_document(raw_text, str(filepath))
        chunks = chunk_document(doc)
        print(f"    → {len(chunks)} chunks")

        ids: List[str] = []
        embeddings: List[List[float]] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{filepath.stem}_{i:04d}"
            embedding = get_embedding(chunk["text"])

            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(chunk["text"])
            metadatas.append(chunk["metadata"])

        if ids:
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

        total_chunks += len(chunks)

    print(f"\n✓ Hoàn thành! Tổng số chunks đã index: {total_chunks}")
    print(f"✓ ChromaDB lưu tại: {db_dir}")


# =============================================================================
# STEP 5: INSPECT / KIỂM TRA
# =============================================================================

def list_chunks(db_dir: Path = CHROMA_DB_DIR, n: int = 5) -> None:
    """
    In ra n chunk đầu tiên trong ChromaDB để kiểm tra chất lượng index.
    """
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_dir))
        collection = client.get_collection("rag_lab")
        results = collection.get(limit=n, include=["documents", "metadatas"])

        print(f"\n=== Top {n} chunks trong index ===\n")
        for i, (doc, meta) in enumerate(zip(results["documents"], results["metadatas"])):
            print(f"[Chunk {i + 1}]")
            print(f"  Source    : {meta.get('source', 'N/A')}")
            print(f"  Section   : {meta.get('section', 'N/A')}")
            print(f"  Department: {meta.get('department', 'N/A')}")
            print(f"  Eff. Date : {meta.get('effective_date', 'N/A')}")
            print(f"  Access    : {meta.get('access', 'N/A')}")
            print(f"  Preview   : {doc[:160].replace(chr(10), ' ')}...")
            print()
    except Exception as e:
        print(f"Lỗi khi đọc index: {e}")
        print("Hãy chạy build_index() trước.")


def inspect_metadata_coverage(db_dir: Path = CHROMA_DB_DIR) -> None:
    """
    Kiểm tra phân phối metadata trong toàn bộ index.
    In báo cáo: tổng chunks, phân bố department, chunks thiếu effective_date.
    """
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_dir))
        collection = client.get_collection("rag_lab")
        results = collection.get(include=["metadatas"])

        metadatas = results["metadatas"]
        total = len(metadatas)
        print(f"\n=== Metadata Coverage Report ===")
        print(f"Tổng chunks: {total}")

        departments: Dict[str, int] = {}
        missing_date = 0
        missing_source = 0

        for meta in metadatas:
            dept = meta.get("department", "unknown") or "unknown"
            departments[dept] = departments.get(dept, 0) + 1

            if not meta.get("effective_date") or meta["effective_date"] == "unknown":
                missing_date += 1
            if not meta.get("source"):
                missing_source += 1

        print("\nPhân bố theo department:")
        for dept, count in sorted(departments.items(), key=lambda x: -x[1]):
            pct = count / total * 100
            print(f"  {dept:<20}: {count:>4} chunks ({pct:.1f}%)")

        print(f"\nChunks thiếu effective_date: {missing_date} / {total}")
        print(f"Chunks thiếu source        : {missing_source} / {total}")

    except Exception as e:
        print(f"Lỗi: {e}. Hãy chạy build_index() trước.")


def query_index(query: str, n_results: int = 3, db_dir: Path = CHROMA_DB_DIR) -> None:
    """
    Thực hiện semantic search đơn giản để kiểm tra chất lượng retrieval.

    Args:
        query: câu hỏi / từ khóa tìm kiếm
        n_results: số chunk trả về
    """
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_dir))
        collection = client.get_collection("rag_lab")

        query_embedding = get_embedding(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        print(f'\n=== Kết quả tìm kiếm: "{query}" ===\n')
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            score = 1 - dist   # cosine similarity
            print(f"[{i + 1}] Score: {score:.4f}")
            print(f"  Source  : {meta.get('source', 'N/A')}")
            print(f"  Section : {meta.get('section', 'N/A')}")
            print(f"  Preview : {doc[:200].replace(chr(10), ' ')}...")
            print()

    except Exception as e:
        print(f"Lỗi khi query: {e}")
        print("Hãy chạy build_index() trước.")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Sprint 1: Build RAG Index")
    print("=" * 60)

    # Kiểm tra docs
    doc_files = list(DOCS_DIR.glob("*.txt"))
    print(f"\nTìm thấy {len(doc_files)} tài liệu:")
    for f in doc_files:
        print(f"  - {f.name}")

    # Khởi tạo model (gán vào global device + embedding_model)
    initialize_model()

    # ── Test preprocess + chunking (không cần ChromaDB) ──────────────────────
    if doc_files:
        print("\n--- Test preprocess + chunking ---")
        filepath = doc_files[0]
        raw = filepath.read_text(encoding="utf-8")
        doc = preprocess_document(raw, str(filepath))
        chunks = chunk_document(doc)

        print(f"\nFile    : {filepath.name}")
        print(f"Metadata: {doc['metadata']}")
        print(f"Số chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\n  [Chunk {i + 1}] Section: {chunk['metadata']['section']}")
            print(f"  Len   : {len(chunk['text'])} ký tự")
            print(f"  Text  : {chunk['text'][:180].replace(chr(10), ' ')}...")

    # ── Build full index ──────────────────────────────────────────────────────
    print("\n--- Build Full Index ---")
    build_index()

    # ── Kiểm tra index ────────────────────────────────────────────────────────
    list_chunks(n=5)
    inspect_metadata_coverage()

    # ── Test query ────────────────────────────────────────────────────────────
    print("\n--- Test Semantic Search ---")
    query_index("chính sách hoàn tiền", n_results=3)

    print("\n✓ Sprint 1 hoàn thành!")
