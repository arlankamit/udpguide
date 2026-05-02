# utils/doc_loaders.py
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import re

import mammoth
from docx import Document as DocxDocument
from pdfminer.high_level import extract_text as pdf_extract
# pypdf в requirements есть — можно использовать как запасной план для PDF при пустом выводе
from pypdf import PdfReader

SUPPORTED_EXT = {".docx", ".txt", ".pdf"}


@dataclass
class LoadedDoc:
    path: Path
    text: str


def _normalize_text(text: str) -> str:
    """
    Аккуратная нормализация под ГОСТ/ТР ТС:
    - небуквальные пробелы -> обычные
    - мягкие переносы убираем
    - слепленные знаки препинания → пробел
    - сжимаем множественные пробелы
    - нормализуем пустые строки (оставляем двойной перенос как разделитель)
    """
    if not text:
        return ""

    # неразрывные пробелы и тонкие пробелы
    text = text.replace("\xa0", " ").replace("\u2009", " ")
    # мягкие переносы (optional hyphen)
    text = text.replace("\u00ad", "")
    # иногда pdfminer склеивает "слово,следующее" → добавим пробел после пунктуации
    text = re.sub(r"([.,;:])(\S)", r"\1 \2", text)
    # табы → пробел
    text = text.replace("\t", " ")
    # схлопываем повторные пробелы
    text = re.sub(r"[ ]{2,}", " ", text)
    # нормализуем пустые строки
    # сначала убираем хвостовые пробелы в строках
    text = re.sub(r"[ \t]+\n", "\n", text)
    # затем приводим к максимуму двух подряд \n как разделителям абзацев
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _read_docx(path: Path) -> str:
    # 1) быстрый путь через mammoth (лучше вытягивает «сырой» текст)
    try:
        with path.open("rb") as f:
            txt = mammoth.extract_raw_text(f).value or ""
    except Exception:
        txt = ""

    # 2) если mammoth вернул пусто — fallback на python-docx
    if not txt.strip():
        try:
            d = DocxDocument(path)
            txt = "\n".join(p.text for p in d.paragraphs)
        except Exception:
            txt = ""

    return txt


def _read_pdf(path: Path) -> str:
    # 1) pdfminer — часто даёт лучший плоский текст
    try:
        txt = pdf_extract(str(path)) or ""
    except Exception:
        txt = ""

    # 2) если пусто — пробуем pypdf как fallback
    if not txt.strip():
        try:
            reader = PdfReader(str(path))
            pages = []
            for p in reader.pages:
                try:
                    pages.append(p.extract_text() or "")
                except Exception:
                    pages.append("")
            txt = "\n".join(pages)
        except Exception:
            txt = ""

    return txt


def load_file(path: Path) -> LoadedDoc:
    ext = path.suffix.lower()

    if ext == ".txt":
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            # последняя надежда — как бинарь с латин-1
            text = path.read_bytes().decode("latin-1", errors="ignore")

    elif ext == ".docx":
        text = _read_docx(path)

    elif ext == ".pdf":
        text = _read_pdf(path)

    else:
        raise ValueError(f"Unsupported extension: {ext}")

    text = _normalize_text(text)
    return LoadedDoc(path=path, text=text)
