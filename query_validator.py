# query_validator.py - Валидация и фильтрация запросов
from __future__ import annotations

import re
from typing import Tuple, Optional
from enum import Enum

from config import config


class QueryCategory(Enum):
    """Категории запросов"""
    INSTRUCTION = "инструкции"
    NORMATIVE = "нормативы"
    EQUIPMENT = "оборудование"
    PROCEDURE = "процедуры"
    SAFETY = "техника безопасности"
    UNKNOWN = "неизвестно"


class ValidationResult:
    """Результат валидации запроса"""
    
    def __init__(self, is_valid: bool, category: QueryCategory, 
                 message: Optional[str] = None, normalized_query: Optional[str] = None):
        self.is_valid = is_valid
        self.category = category
        self.message = message
        self.normalized_query = normalized_query or ""


class QueryValidator:
    """Валидатор запросов с контекстной фильтрацией"""
    
    # Ключевые слова для категорий (на русском и казахском)
    CATEGORY_KEYWORDS = {
        QueryCategory.INSTRUCTION: [
            "инструкция", "руководство", "как", "способ", "метод",
            "нұсқаулық", "қалай"  # казахский
        ],
        QueryCategory.NORMATIVE: [
            "гост", "тр тс", "норматив", "стандарт", "требование", "пдк",
            "мемст", "стандарт", "талап"  # казахский
        ],
        QueryCategory.EQUIPMENT: [
            "анализатор", "прибор", "оборудование", "устройство", "ра-915",
            "аспап", "құрылғы", "жабдық"  # казахский
        ],
        QueryCategory.PROCEDURE: [
            "процедура", "методика", "анализ", "измерение", "сop", "соп",
            "процедура", "талдау", "өлшеу"  # казахский
        ],
        QueryCategory.SAFETY: [
            "безопасность", "техника безопасности", "сиз", "опасность", "защита",
            "қауіпсіздік", "қорғану"  # казахский
        ]
    }
    
    # Запрещенные паттерны (вне лабораторного контекста)
    FORBIDDEN_PATTERNS = [
        r"\b(политик|выбор|партия|президент|губернатор)\b",
        r"\b(религи|бог|церковь|мечеть)\b",
        r"\b(кредит|инвестиц|акци|биржа)\b",
        r"\b(лечение|диагноз|болезнь|симптом)\b",
        r"\b(личн\w+\s+данн|паспорт|инн)\b"
    ]
    
    # Паттерны для технических вопросов
    TECHNICAL_PATTERNS = [
        r"\b(ртут[ьи]|меркурий|hg)\b",
        r"\b(концентраци|пдк|норм)\b",
        r"\b(анализ|измерение|проб)\b",
        r"\b(калибровк|поверк)\b",
        r"\b(температур|влажност|давлени)\b"
    ]
    
    def __init__(self):
        self.forbidden_regex = re.compile(
            "|".join(self.FORBIDDEN_PATTERNS), 
            re.IGNORECASE
        )
        self.technical_regex = re.compile(
            "|".join(self.TECHNICAL_PATTERNS),
            re.IGNORECASE
        )
    
    def validate(self, query: str) -> ValidationResult:
        """Валидирует запрос пользователя"""
        
        # 1. Проверка длины
        if len(query) < config.security.min_question_length:
            return ValidationResult(
                is_valid=False,
                category=QueryCategory.UNKNOWN,
                message="Вопрос слишком короткий. Пожалуйста, сформулируйте более подробно."
            )
        
        if len(query) > config.security.max_question_length:
            return ValidationResult(
                is_valid=False,
                category=QueryCategory.UNKNOWN,
                message=f"Вопрос слишком длинный (макс. {config.security.max_question_length} символов)."
            )
        
        # 2. Нормализация текста
        normalized = self._normalize_query(query)
        
        # 3. Проверка на запрещенные темы
        if self.forbidden_regex.search(normalized):
            return ValidationResult(
                is_valid=False,
                category=QueryCategory.UNKNOWN,
                message="Ваш вопрос выходит за рамки лабораторной системы. Пожалуйста, задавайте вопросы только по инструкциям, нормативам, оборудованию и процедурам."
            )
        
        # 4. Определение категории
        category = self._detect_category(normalized)
        
        # 5. Проверка на релевантность (есть ли технические термины)
        if category == QueryCategory.UNKNOWN and not self.technical_regex.search(normalized):
            return ValidationResult(
                is_valid=False,
                category=QueryCategory.UNKNOWN,
                message="Вопрос не связан с лабораторной деятельностью. Система отвечает только на вопросы по нормативам, инструкциям, оборудованию, процедурам и технике безопасности."
            )
        
        return ValidationResult(
            is_valid=True,
            category=category,
            normalized_query=normalized
        )
    
    def _normalize_query(self, query: str) -> str:
        """Нормализация запроса"""
        # Приведение к нижнему регистру
        normalized = query.lower().strip()
        
        # Удаление избыточных пробелов
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Удаление специальных символов (оставляем буквы, цифры, основные знаки)
        normalized = re.sub(r'[^\w\s\-.,?!№°%]', '', normalized, flags=re.UNICODE)
        
        return normalized
    
    def _detect_category(self, query: str) -> QueryCategory:
        """Определяет категорию запроса"""
        scores = {cat: 0 for cat in QueryCategory if cat != QueryCategory.UNKNOWN}
        
        # Подсчет совпадений ключевых слов
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query:
                    scores[category] += 1
        
        # Возвращаем категорию с максимальным скором
        if not any(scores.values()):
            return QueryCategory.UNKNOWN
        
        return max(scores.items(), key=lambda x: x[1])[0]
    
    def get_category_prompt_hint(self, category: QueryCategory) -> str:
        """Возвращает подсказку для промпта в зависимости от категории"""
        hints = {
            QueryCategory.INSTRUCTION: "Предоставь пошаговую инструкцию со ссылками на разделы документа.",
            QueryCategory.NORMATIVE: "Укажи точные нормативные значения с единицами измерения и ссылками на документы.",
            QueryCategory.EQUIPMENT: "Опиши технические характеристики, применение и требования к эксплуатации.",
            QueryCategory.PROCEDURE: "Перечисли последовательность действий с указанием критических точек контроля.",
            QueryCategory.SAFETY: "⚠️ Обязательно укажи все требования техники безопасности и СИЗ."
        }
        return hints.get(category, "")
