# ingest.py
import argparse
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from settings import SOURCE_DIR, INDEX_DIR, settings
from utils.doc_loaders import load_file, SUPPORTED_EXT
from utils.textsplit import split_into_chunks

# Файлы индекса
META_FILE = INDEX_DIR / "meta.npy"     # метаданные (источник)
VEC_FILE = INDEX_DIR / "index.faiss"  # faiss индекс
SRC_FILE = INDEX_DIR / "sources.npy"  # сами тексты чанков


def _scan_sources():
    """Находит все поддерживаемые файлы в SOURCE_DIR."""
    return [p for p in SOURCE_DIR.glob("**/*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXT]


def rebuild():
    """Полная пересборка индекса с нуля."""
    model = SentenceTransformer(settings.model_name)
    all_chunks, meta, src = [], [], []

    for path in _scan_sources():
        try:
            doc = load_file(path)
            chunks = split_into_chunks(doc.text, settings.chunk_chars, settings.chunk_overlap)
            for c in chunks:
                all_chunks.append(c)
                meta.append({"source": path.name})
                src.append(c)
        except Exception as e:
            print(f"[WARN] Ошибка загрузки {path}: {e}")

    if not all_chunks:
        raise SystemExit("Нет документов для индексации.")

    embs = model.encode(all_chunks, normalize_embeddings=True, convert_to_numpy=True)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    faiss.write_index(index, str(VEC_FILE))
    np.save(META_FILE, np.array(meta, dtype=object), allow_pickle=True)
    np.save(SRC_FILE, np.array(src, dtype=object), allow_pickle=True)

    print(f"[OK] Построен индекс: {len(all_chunks)} chunks из {len(meta)} документов.")


def add(files: list[Path]):
    """Добавляет новые файлы в существующий индекс (если нет — пересобирает)."""
    if not VEC_FILE.exists():
        print("[INFO] Индекса ещё нет — пересобираем с нуля.")
        return rebuild()

    model = SentenceTransformer(settings.model_name)
    index = faiss.read_index(str(VEC_FILE))
    meta = np.load(META_FILE, allow_pickle=True).tolist()
    src = np.load(SRC_FILE, allow_pickle=True).tolist()

    new_chunks, new_meta = [], []
    for p in files:
        try:
            doc = load_file(p)
            chunks = split_into_chunks(doc.text, settings.chunk_chars, settings.chunk_overlap)
            new_chunks.extend(chunks)
            new_meta.extend([{"source": p.name} for _ in chunks])
        except Exception as e:
            print(f"[WARN] Ошибка загрузки {p}: {e}")

    if not new_chunks:
        print("[INFO] Новых чанков нет — индексация не требуется.")
        return

    embs = model.encode(new_chunks, normalize_embeddings=True, convert_to_numpy=True)
    index.add(embs)
    meta.extend(new_meta)
    src.extend(new_chunks)

    faiss.write_index(index, str(VEC_FILE))
    np.save(META_FILE, np.array(meta, dtype=object), allow_pickle=True)
    np.save(SRC_FILE, np.array(src, dtype=object), allow_pickle=True)

    print(f"[OK] Добавлено {len(new_chunks)} новых chunks из {len(new_meta)} файлов.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Индексация документов в FAISS")
    ap.add_argument("--rebuild", action="store_true", help="пересобрать индекс с нуля")
    ap.add_argument("--add", nargs="*", help="добавить указанные файлы в индекс")
    args = ap.parse_args()

    if args.rebuild:
        rebuild()
    elif args.add:
        add([Path(p) for p in args.add])
    else:
        ap.print_help()
