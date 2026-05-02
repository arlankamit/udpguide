# app_enhanced.py - Улучшенное приложение с полной системой безопасности и мониторинга
from __future__ import annotations

import os
from dotenv import load_dotenv
load_dotenv()

import time
import asyncio
import traceback
from typing import List, Optional
from datetime import datetime

import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, Request, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer

# Новые модули
from config import config, INDEX_DIR, SOURCE_DIR
from middleware import RateLimiter, RateLimitMiddleware, LLMHealthMonitor, timeout_context
from faq_manager import FAQManager, FAQEntry
from query_validator import QueryValidator, ValidationResult
from analytics import AnalyticsManager, QueryLog

# Старые модули (совместимость)
from ingest import add as add_to_index
from prompts import system_prompt, make_user_prompt
from utils.doc_loaders import load_file

# читабельные заголовки документов
DISPLAY_TITLES = {
    "Для ИИ Анализатор.docx": "Анализатор ртути «РА-915M» с пиролитической приставкой «ПИРО-915»",
    "4294827605.docx": "ГОСТ 26927-86 «Сырье и продукты пищевые. Методы определения ртути»",
    "h11t0000880.10-11-2024.rus.docx": "ТР ТС 021/2011 «О безопасности пищевой продукции»",
    "h12ev000034.15-06-2012.rus.docx": "ТР ТС 027/2012 «О безопасности отдельных видов специализированной пищевой продукции»",
    "h12ev000058.27-02-2024.rus.docx": "ТР ТС 029/2012 «Требования безопасности пищевых добавок, ароматизаторов»",
    "h13ev000067.10-07-2024.rus.docx": "ТР ТС 033/2013 «О безопасности молока и молочной продукции»",
    "h17ev000045.08-05-2022.rus.docx": "ТР ТС 044/2017 «О безопасности упакованной питьевой воды»",
}


# ------------------------- FastAPI App -------------------------
app = FastAPI(
    title="Lab AI Guide - Enhanced",
    description="Интеллектуальный лабораторный помощник с системой безопасности и мониторинга",
    version="2.0"
)

# Глобальные менеджеры
rate_limiter = RateLimiter()
llm_monitor = LLMHealthMonitor()
faq_manager = FAQManager()
query_validator = QueryValidator()
analytics_manager = AnalyticsManager()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate-limiting middleware
app.add_middleware(RateLimitMiddleware, rate_limiter=rate_limiter)


# ------------------------- Globals -------------------------
_model = None
_index = None
_meta = None
_src = None

_llm_mode = None
_tok = None
_causal = None
_oclient = None


# ------------------------- Startup / Shutdown -------------------------
@app.on_event("startup")
async def startup():
    """Инициализация при запуске"""
    print("[STARTUP] Инициализация системы...")
    _init_llm()
    
    # Фоновая задача мониторинга LLM
    asyncio.create_task(background_llm_health_check())
    
    # Сохранение аналитики при завершении
    asyncio.create_task(periodic_analytics_save())
    
    print(f"[STARTUP] ✓ Режим LLM: {_llm_mode}")
    print(f"[STARTUP] ✓ FAQ записей: {len(faq_manager.faq_entries)}")
    print(f"[STARTUP] ✓ Шаблонов: {len(faq_manager.templates)}")


@app.on_event("shutdown")
async def shutdown():
    """Сохранение данных при остановке"""
    print("[SHUTDOWN] Сохранение аналитики...")
    analytics_manager.save_analytics()
    print("[SHUTDOWN] Завершение работы.")


async def background_llm_health_check():
    """Фоновая проверка здоровья LLM"""
    while True:
        await asyncio.sleep(config.llm_monitoring.health_check_interval_seconds)
        try:
            # Простой тестовый промпт
            await llm_monitor.health_check(
                lambda p: _llm_answer_sync(p),
                test_prompt="тест"
            )
        except Exception as e:
            print(f"[LLM HEALTH] Ошибка проверки: {e}")


async def periodic_analytics_save():
    """Периодическое сохранение аналитики"""
    while True:
        await asyncio.sleep(300)  # каждые 5 минут
        analytics_manager.save_analytics()


# ------------------------- Index I/O -------------------------
def _load_index():
    """Lazy-load FAISS + meta"""
    global _model, _index, _meta, _src
    if _model is None:
        _model = SentenceTransformer(config.vector.model_name)
    if _index is None:
        faiss_path = INDEX_DIR / "index.faiss"
        meta_path = INDEX_DIR / "meta.npy"
        src_path = INDEX_DIR / "sources.npy"
        if not (faiss_path.exists() and meta_path.exists() and src_path.exists()):
            raise RuntimeError("Индекс не найден. Сначала выполните: python ingest.py --rebuild")
        _index = faiss.read_index(str(faiss_path))
        _meta = np.load(meta_path, allow_pickle=True)
        _src = np.load(src_path, allow_pickle=True)


def _search_snippets(q: str, top_k: int):
    """FAISS семантический поиск"""
    if _index is None:
        _load_index()
    q_emb = _model.encode([q], normalize_embeddings=True, convert_to_numpy=True)
    D, I = _index.search(q_emb, top_k)
    snippets = []
    for idx in I[0]:
        if idx == -1:
            continue
        snippets.append({
            "source": _meta[idx]["source"],
            "text": str(_src[idx])[:1500],
        })
    return snippets


# ------------------------- LLM Init / Answer -------------------------
def _init_llm():
    """Инициализация LLM"""
    global _llm_mode, _tok, _causal, _oclient
    if _llm_mode is not None:
        return

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if base_url or api_key:
        from openai import OpenAI
        _oclient = OpenAI(base_url=base_url, api_key=api_key or "ollama")
        _llm_mode = "openai"
        app.state.llm_model = model_name
        return

    # Fallback: transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    local_name = os.getenv("LLM_TRANSFORMERS_MODEL", "microsoft/Phi-3-mini-4k-instruct")
    _tok = AutoTokenizer.from_pretrained(local_name, trust_remote_code=True)
    _causal = AutoModelForCausalLM.from_pretrained(
        local_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    if torch.cuda.is_available():
        _causal = _causal.to("cuda")
    _llm_mode = "transformers"
    app.state.llm_model = local_name


def _llm_answer_sync(prompt: str) -> str:
    """Синхронная генерация ответа LLM"""
    _init_llm()
    
    if _llm_mode == "openai":
        model = app.state.llm_model
        resp = _oclient.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )
        return resp.choices[0].message.content
    else:
        # Transformers
        messages = f"<|system|>{system_prompt}</|system|>\n<|user|>{prompt}</|user|>\n<|assistant|>"
        inputs = _tok(messages, return_tensors="pt")
        import torch
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        out = _causal.generate(**inputs, max_new_tokens=700, temperature=0.1, do_sample=False)
        text = _tok.decode(out[0], skip_special_tokens=True)
        if "<|assistant|>" in text:
            text = text.split("<|assistant|>")[-1].strip()
        return text


async def _llm_answer_with_retry(prompt: str) -> str:
    """LLM с retry и fallback"""
    for attempt in range(config.llm_monitoring.max_retries):
        try:
            # Timeout контроль
            async with timeout_context(config.llm_monitoring.max_response_time_seconds):
                answer = await asyncio.to_thread(_llm_answer_sync, prompt)
                return answer
        except asyncio.TimeoutError:
            if attempt < config.llm_monitoring.max_retries - 1:
                await asyncio.sleep(config.llm_monitoring.retry_delay_seconds)
                continue
            else:
                # Fallback ответ
                if config.llm_monitoring.fallback_enabled:
                    return "⚠️ Система временно перегружена. Попробуйте упростить вопрос или повторить позже."
                raise
        except Exception as e:
            if attempt < config.llm_monitoring.max_retries - 1:
                await asyncio.sleep(config.llm_monitoring.retry_delay_seconds)
                continue
            raise


# ------------------------- API Endpoints -------------------------
@app.get("/health")
def health():
    """Health check с подробной информацией"""
    return {
        "ok": True,
        "llm_mode": _llm_mode,
        "llm_healthy": llm_monitor.is_healthy,
        "avg_response_time_ms": f"{llm_monitor.get_avg_response_time() * 1000:.0f}",
        "faq_entries": len(faq_manager.faq_entries),
        "templates": len(faq_manager.templates)
    }


@app.get("/files")
async def list_docs():
    """Список документов"""
    files = []
    for p in SOURCE_DIR.glob("**/*"):
        if p.is_file():
            try:
                size = p.stat().st_size
            except Exception:
                size = None
            files.append({
                "name": p.name,
                "title": DISPLAY_TITLES.get(p.name, p.name),
                "size": size
            })
    files.sort(key=lambda x: x["title"].lower())
    return files


@app.get("/doc")
async def get_doc(name: str, max_chars: int = 4000):
    """Предпросмотр документа"""
    path = SOURCE_DIR / name
    if not path.exists() or not path.is_file():
        return "Файл не найден"
    try:
        ld = load_file(path)
        return ld.text[:max_chars]
    except Exception as e:
        return f"Ошибка чтения: {e}"


class AskIn(BaseModel):
    question: str
    top_k: int | None = None


@app.post("/ask")
async def ask(payload: AskIn, request: Request):
    """
    Главный эндпоинт: валидация → FAQ → RAG → LLM → логирование
    """
    start_time = time.time()
    q = (payload.question or "").strip()
    client_ip = request.client.host if request.client else "unknown"
    
    # 1. Валидация запроса
    validation = query_validator.validate(q)
    if not validation.is_valid:
        analytics_manager.log_query(QueryLog(
            timestamp=datetime.now().isoformat(),
            client_ip=client_ip,
            question=q,
            category="invalid",
            answered_from_faq=False,
            response_time_ms=0,
            sources_used=[],
            success=False,
            error=validation.message
        ))
        return JSONResponse({"answer": validation.message, "sources": []}, status_code=400)
    
    # 2. Проверка FAQ (быстрый путь)
    faq_match = faq_manager.find_faq_match(q)
    if faq_match:
        elapsed = (time.time() - start_time) * 1000
        analytics_manager.log_query(QueryLog(
            timestamp=datetime.now().isoformat(),
            client_ip=client_ip,
            question=q,
            category=faq_match.category,
            answered_from_faq=True,
            response_time_ms=elapsed,
            sources_used=["FAQ"],
            success=True
        ))
        return {
            "answer": f"📌 {faq_match.answer}",
            "sources": ["Часто задаваемые вопросы (FAQ)"],
            "from_faq": True,
            "llm": None
        }
    
    # 3. RAG: поиск в индексе
    top_k = payload.top_k or config.vector.top_k
    try:
        _load_index()
    except Exception as e:
        error_msg = f"Индекс недоступен: {e}"
        analytics_manager.log_query(QueryLog(
            timestamp=datetime.now().isoformat(),
            client_ip=client_ip,
            question=q,
            category=validation.category.value,
            answered_from_faq=False,
            response_time_ms=0,
            sources_used=[],
            success=False,
            error=error_msg
        ))
        return JSONResponse({"answer": error_msg, "sources": []}, status_code=500)
    
    snippets = _search_snippets(q, top_k)
    if not snippets:
        no_data_msg = "Нет релевантных документов в базе по вашему запросу."
        elapsed = (time.time() - start_time) * 1000
        analytics_manager.log_query(QueryLog(
            timestamp=datetime.now().isoformat(),
            client_ip=client_ip,
            question=q,
            category=validation.category.value,
            answered_from_faq=False,
            response_time_ms=elapsed,
            sources_used=[],
            success=True
        ))
        return {"answer": no_data_msg, "sources": [], "llm": getattr(app.state, "llm_model", None)}
    
    # 4. Формируем промпт с категорийной подсказкой
    prompt = make_user_prompt(q, snippets)
    category_hint = query_validator.get_category_prompt_hint(validation.category)
    if category_hint:
        prompt += f"\n\nДополнительная инструкция: {category_hint}"
    
    # 5. LLM генерация с retry
    try:
        answer = await _llm_answer_with_retry(prompt)
    except Exception as e:
        error_msg = f"LLM error: {type(e).__name__}: {e}"
        elapsed = (time.time() - start_time) * 1000
        analytics_manager.log_query(QueryLog(
            timestamp=datetime.now().isoformat(),
            client_ip=client_ip,
            question=q,
            category=validation.category.value,
            answered_from_faq=False,
            response_time_ms=elapsed,
            sources_used=[s["source"] for s in snippets],
            success=False,
            error=error_msg
        ))
        return JSONResponse({
            "answer": None,
            "error": error_msg,
            "sources": []
        }, status_code=500)
    
    # 6. Логирование успешного запроса
    elapsed = (time.time() - start_time) * 1000
    src_files = [s["source"] for s in snippets]
    src_titles = [DISPLAY_TITLES.get(fn, fn) for fn in src_files]
    
    analytics_manager.log_query(QueryLog(
        timestamp=datetime.now().isoformat(),
        client_ip=client_ip,
        question=q,
        category=validation.category.value,
        answered_from_faq=False,
        response_time_ms=elapsed,
        sources_used=src_files,
        success=True
    ))
    
    return {
        "answer": answer,
        "sources": src_titles,
        "sources_files": src_files,
        "from_faq": False,
        "category": validation.category.value,
        "llm": getattr(app.state, "llm_model", None)
    }


@app.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    """Загрузка новых документов"""
    saved_paths = []
    for f in files:
        dest = SOURCE_DIR / f.filename
        with dest.open("wb") as out:
            out.write(await f.read())
        saved_paths.append(dest)
    
    try:
        add_to_index(saved_paths)
        global _index
        _index = None
        return {"ok": True, "added": [p.name for p in saved_paths]}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/stats")
async def get_statistics(days: int = 7):
    """Статистика использования системы"""
    return analytics_manager.get_statistics(days)


@app.get("/faq")
async def list_faq():
    """Список FAQ"""
    return {
        "entries": [
            {
                "question": e.question,
                "answer": e.answer,
                "category": e.category
            }
            for e in faq_manager.faq_entries
        ]
    }


@app.get("/templates")
async def list_templates():
    """Список шаблонов"""
    return {
        "templates": [
            {
                "name": name,
                "category": tpl.category,
                "variables": tpl.variables
            }
            for name, tpl in faq_manager.templates.items()
        ]
    }


@app.get("/debug/system")
async def debug_system():
    """Диагностика системы"""
    return {
        "llm": {
            "mode": _llm_mode,
            "model": getattr(app.state, "llm_model", None),
            "healthy": llm_monitor.is_healthy,
            "avg_response_ms": f"{llm_monitor.get_avg_response_time() * 1000:.0f}",
            "errors": llm_monitor.error_count
        },
        "rate_limit": {
            "max_per_minute": config.rate_limit.max_requests_per_minute,
            "max_per_hour": config.rate_limit.max_requests_per_hour
        },
        "index": {
            "loaded": _index is not None,
            "size": len(_meta) if _meta is not None else 0
        },
        "faq": {
            "entries": len(faq_manager.faq_entries),
            "templates": len(faq_manager.templates)
        }
    }