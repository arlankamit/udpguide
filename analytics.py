# analytics.py - Логирование и аналитика запросов
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict

from config import config


@dataclass
class QueryLog:
    """Запись о запросе пользователя"""
    timestamp: str
    client_ip: str
    question: str
    category: str
    answered_from_faq: bool
    response_time_ms: float
    sources_used: List[str]
    success: bool
    error: Optional[str] = None
    
    def to_dict(self) -> dict:
        return asdict(self)


class AnalyticsManager:
    """Менеджер аналитики и логирования"""
    
    def __init__(self):
        self.logger = self._setup_logger()
        self.analytics_cache: List[QueryLog] = []
        self._load_analytics()
    
    def _setup_logger(self) -> logging.Logger:
        """Настройка логгера для запросов"""
        logger = logging.getLogger("lab_ai_queries")
        logger.setLevel(logging.INFO)
        
        # Файловый handler
        if config.logging.log_queries:
            config.logging.log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(config.logging.log_file, encoding='utf-8')
            fh.setLevel(logging.INFO)
            
            # Формат: timestamp | IP | вопрос | категория | источники
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        
        return logger
    
    def log_query(self, log_entry: QueryLog):
        """Логирует запрос"""
        # Текстовый лог
        if config.logging.log_queries:
            msg = (
                f"IP={log_entry.client_ip} | "
                f"Q='{log_entry.question[:100]}' | "
                f"Cat={log_entry.category} | "
                f"FAQ={log_entry.answered_from_faq} | "
                f"Time={log_entry.response_time_ms:.0f}ms | "
                f"Success={log_entry.success}"
            )
            if log_entry.error:
                self.logger.error(f"{msg} | Error={log_entry.error}")
            else:
                self.logger.info(msg)
        
        # Кэш для аналитики
        self.analytics_cache.append(log_entry)
        
        # Периодическое сохранение
        if len(self.analytics_cache) >= 50:
            self.save_analytics()
    
    def _load_analytics(self):
        """Загружает аналитику из файла"""
        if config.logging.analytics_file.exists():
            try:
                with open(config.logging.analytics_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.analytics_cache = [QueryLog(**entry) for entry in data.get("queries", [])]
            except Exception as e:
                self.logger.warning(f"Ошибка загрузки аналитики: {e}")
    
    def save_analytics(self):
        """Сохраняет аналитику в файл"""
        try:
            config.logging.analytics_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Очистка старых записей (retention)
            cutoff_date = datetime.now() - timedelta(days=config.logging.retention_days)
            filtered = [
                log for log in self.analytics_cache
                if datetime.fromisoformat(log.timestamp) > cutoff_date
            ]
            
            with open(config.logging.analytics_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "queries": [log.to_dict() for log in filtered],
                    "last_updated": datetime.now().isoformat()
                }, f, ensure_ascii=False, indent=2)
            
            self.analytics_cache = filtered
            
        except Exception as e:
            self.logger.error(f"Ошибка сохранения аналитики: {e}")
    
    def get_statistics(self, days: int = 7) -> Dict:
        """Генерирует статистику за последние N дней"""
        cutoff = datetime.now() - timedelta(days=days)
        recent_logs = [
            log for log in self.analytics_cache
            if datetime.fromisoformat(log.timestamp) > cutoff
        ]
        
        if not recent_logs:
            return {
                "total_queries": 0,
                "period_days": days,
                "message": "Нет данных за указанный период"
            }
        
        # Базовая статистика
        total = len(recent_logs)
        success_count = sum(1 for log in recent_logs if log.success)
        faq_count = sum(1 for log in recent_logs if log.answered_from_faq)
        
        # Средняя время ответа
        avg_response_time = sum(log.response_time_ms for log in recent_logs) / total
        
        # Популярные категории
        categories = defaultdict(int)
        for log in recent_logs:
            categories[log.category] += 1
        
        # Топ источников
        sources = defaultdict(int)
        for log in recent_logs:
            for src in log.sources_used:
                sources[src] += 1
        
        # Часто задаваемые вопросы (по сходству не делаем, просто топ)
        questions = defaultdict(int)
        for log in recent_logs:
            # Берем первые 50 символов как ключ
            q_key = log.question[:50].lower()
            questions[q_key] += 1
        
        return {
            "period_days": days,
            "total_queries": total,
            "success_rate": f"{(success_count/total*100):.1f}%",
            "faq_hit_rate": f"{(faq_count/total*100):.1f}%",
            "avg_response_time_ms": f"{avg_response_time:.0f}",
            "categories": dict(sorted(categories.items(), key=lambda x: x[1], reverse=True)),
            "top_sources": dict(sorted(sources.items(), key=lambda x: x[1], reverse=True)[:10]),
            "top_questions": dict(sorted(questions.items(), key=lambda x: x[1], reverse=True)[:10])
        }
    
    def get_error_summary(self, days: int = 1) -> Dict:
        """Сводка ошибок за период"""
        cutoff = datetime.now() - timedelta(days=days)
        error_logs = [
            log for log in self.analytics_cache
            if not log.success and datetime.fromisoformat(log.timestamp) > cutoff
        ]
        
        if not error_logs:
            return {"errors": 0, "message": "Нет ошибок за период"}
        
        error_types = defaultdict(int)
        for log in error_logs:
            error_types[log.error or "Unknown"] += 1
        
        return {
            "total_errors": len(error_logs),
            "error_types": dict(sorted(error_types.items(), key=lambda x: x[1], reverse=True))
        }
