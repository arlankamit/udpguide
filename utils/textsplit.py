# utils/textsplit.py
from __future__ import annotations
import re

# Эвристика для «заголовков»: номера пунктов, Раздел/Глава/Пункт и т.п.
HEADING_RE = re.compile(
    r"^(?:[0-9]+(?:\.[0-9]+)*)\.?\s|^(?:Глава|Раздел|Пункт|Приложение)\b",
    re.IGNORECASE
)


def split_into_chunks(text: str, chunk_chars: int = 1100, overlap: int = 180) -> list[str]:
    """
    Чанкер, дружелюбный к нормативке:
    - режем по пустым строкам (абзацы)
    - короткие «шапки» (заголовки) подтягиваем к следующему абзацу
    - добавляем overlap между соседними чанками, чтобы не рвать смысл
    - внутри слишком длинных абзацев режем с overlap
    """
    if not text:
        return []

    # 1) первичная разбивка на абзацы
    paragraphs = re.split(r"\n\s*\n", text)

    # 2) склеиваем заголовки с последующим абзацем (чтобы не потерять контекст)
    cleaned = []
    i = 0
    while i < len(paragraphs):
        p = (paragraphs[i] or "").strip()
        if not p:
            i += 1
            continue
        # заголовок небольшой длины — подтянем следующий абзац
        if (len(p) <= 100 and HEADING_RE.search(p)) and i + 1 < len(paragraphs):
            nxt = (paragraphs[i + 1] or "").strip()
            cleaned.append((p + "\n\n" + nxt).strip())
            i += 2
        else:
            cleaned.append(p)
            i += 1

    # 3) накапливаем чанки до лимита, добавляя overlap между чанками
    chunks: list[str] = []
    buf = ""

    def _flush_with_overlap():
        """Сбрасывает buf в chunks и оставляет хвост для overlap."""
        nonlocal buf
        if not buf:
            return ""
        chunks.append(buf)
        tail = buf[-overlap:] if overlap > 0 else ""
        buf = ""
        return tail

    for p in cleaned:
        # если абзац очень длинный — порежем его сам по себе с overlap
        if len(p) > chunk_chars:
            # сначала сбросим текущий буфер (с overlap)
            tail = _flush_with_overlap()
            long = (tail + p) if tail else p
            s = 0
            while s < len(long):
                piece = long[s:s + chunk_chars]
                chunks.append(piece)
                if s + chunk_chars >= len(long):
                    break
                s += chunk_chars - overlap
            continue

        # обычный абзац — пытаемся положить в буфер
        if not buf:
            buf = p
        elif len(buf) + len(p) + 2 <= chunk_chars:
            buf = f"{buf}\n\n{p}"
        else:
            # не помещается — сбрасываем buf и начинаем новый с overlap-хвостом
            tail = _flush_with_overlap()
            buf = f"{tail}{p}" if tail else p

    if buf:
        chunks.append(buf)

    return chunks
