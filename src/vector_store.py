import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
KNOWLEDGE_BASE_PATH  = os.path.join(os.path.dirname(__file__), "..", "docs", "nlp_knowledge_base.txt")
INDEX_PATH           = os.path.join(os.path.dirname(__file__), "..", "docs", "faiss_index.bin")
CHUNKS_PATH          = os.path.join(os.path.dirname(__file__), "..", "docs", "chunks.pkl")
CHUNK_SIZE           = 400   # karakter per chunk
CHUNK_OVERLAP        = 80    # overlap antar chunk


# ──────────────────────────────────────────────
# Fungsi: Membaca & Memotong Dokumen
# ──────────────────────────────────────────────
def load_and_chunk_document(filepath: str) -> list[str]:
    """
    Membaca file teks dan memecahnya menjadi chunk-chunk kecil
    dengan overlap agar konteks tidak terputus.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = []
    start  = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP

    print(f"[VectorStore] Dokumen dipecah menjadi {len(chunks)} chunk.")
    return chunks


# ──────────────────────────────────────────────
# Fungsi: Membuat FAISS Index
# ──────────────────────────────────────────────
def build_index(chunks: list[str], model: SentenceTransformer) -> faiss.IndexFlatL2:
    """
    Mengubah chunk teks menjadi embedding dan menyimpannya
    ke dalam FAISS IndexFlatL2.
    """
    print("[VectorStore] Membuat embedding untuk semua chunk...")
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]
    index     = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print(f"[VectorStore] Index FAISS berhasil dibuat. Total vektor: {index.ntotal}")
    return index


# ──────────────────────────────────────────────
# Fungsi: Simpan & Muat Index
# ──────────────────────────────────────────────
def save_index(index: faiss.IndexFlatL2, chunks: list[str]) -> None:
    """Menyimpan FAISS index dan daftar chunk ke disk."""
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"[VectorStore] Index disimpan ke: {INDEX_PATH}")


def load_index() -> tuple[faiss.IndexFlatL2, list[str]]:
    """Memuat FAISS index dan daftar chunk dari disk."""
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"[VectorStore] Index dimuat. Total vektor: {index.ntotal}")
    return index, chunks


def index_exists() -> bool:
    """Mengecek apakah index sudah pernah dibuat."""
    return os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH)


# ──────────────────────────────────────────────
# Fungsi: Retrieval
# ──────────────────────────────────────────────
def retrieve(
    query: str,
    model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    chunks: list[str],
    top_k: int = 3
) -> list[str]:
    """
    Mencari chunk yang paling relevan dengan query pengguna
    menggunakan similarity search pada FAISS index.

    Returns:
        List string berisi chunk yang paling relevan.
    """
    query_embedding = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_embedding, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            results.append(chunks[idx])

    return results


# ──────────────────────────────────────────────
# Entry Point: Build Index
# ──────────────────────────────────────────────
def initialize_vector_store(force_rebuild: bool = False) -> tuple[SentenceTransformer, faiss.IndexFlatL2, list[str]]:
    """
    Inisialisasi vector store:
    - Jika index belum ada atau force_rebuild=True, maka buat ulang.
    - Jika sudah ada, muat dari disk.

    Returns:
        (embedding_model, faiss_index, chunks)
    """
    print("[VectorStore] Memuat embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    if not index_exists() or force_rebuild:
        print("[VectorStore] Index belum ada. Membangun index baru...")
        chunks = load_and_chunk_document(KNOWLEDGE_BASE_PATH)
        index  = build_index(chunks, model)
        save_index(index, chunks)
    else:
        print("[VectorStore] Index ditemukan. Memuat dari disk...")
        index, chunks = load_index()

    return model, index, chunks


if __name__ == "__main__":
    # Jalankan file ini langsung untuk build index pertama kali
    initialize_vector_store(force_rebuild=True)
    print("\n✅ Vector store berhasil diinisialisasi!")
