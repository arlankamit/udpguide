# settings.py
from pathlib import Path
from pydantic import BaseModel

# Базовые директории
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SOURCE_DIR = DATA_DIR / "source"
INDEX_DIR = DATA_DIR / "index"

INDEX_DIR.mkdir(parents=True, exist_ok=True)
SOURCE_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    # Конфиг для sentence-transformers
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_chars: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5

    # Убираем конфликт имён "model_*"
    model_config = {
        "protected_namespaces": ()
    }


settings = Settings()
