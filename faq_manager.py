# faq_manager.py - Управление FAQ и шаблонами ответов
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, List, Dict
from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer

from config import config


@dataclass
class FAQEntry:
    """Запись в FAQ"""
    question: str
    answer: str
    category: str
    keywords: List[str]
    
    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "keywords": self.keywords
        }


@dataclass
class ResponseTemplate:
    """Шаблон ответа"""
    name: str
    template: str
    category: str
    variables: List[str]
    
    def format(self, **kwargs) -> str:
        """Форматирует шаблон с переменными"""
        return self.template.format(**kwargs)
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "template": self.template,
            "category": self.category,
            "variables": self.variables
        }


class FAQManager:
    """Менеджер FAQ с семантическим поиском"""
    
    def __init__(self):
        self.faq_entries: List[FAQEntry] = []
        self.templates: Dict[str, ResponseTemplate] = {}
        self.model: Optional[SentenceTransformer] = None
        self.faq_embeddings: Optional[np.ndarray] = None
        
        # Загружаем данные
        self._load_faq()
        self._load_templates()
        self._initialize_default_content()
    
    def _load_faq(self):
        """Загружает FAQ из файла"""
        if config.faq.faq_file.exists():
            try:
                with open(config.faq.faq_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.faq_entries = [
                        FAQEntry(**entry) for entry in data.get("entries", [])
                    ]
            except Exception as e:
                print(f"[WARN] Ошибка загрузки FAQ: {e}")
    
    def _load_templates(self):
        """Загружает шаблоны из файла"""
        if config.faq.templates_file.exists():
            try:
                with open(config.faq.templates_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for tpl_data in data.get("templates", []):
                        tpl = ResponseTemplate(**tpl_data)
                        self.templates[tpl.name] = tpl
            except Exception as e:
                print(f"[WARN] Ошибка загрузки шаблонов: {e}")
    
    def _initialize_default_content(self):
        """Инициализирует дефолтный FAQ и шаблоны"""
        if not self.faq_entries:
            # Дефолтные FAQ для лабораторной системы
            default_faq = [
                FAQEntry(
                    question="Как правильно провести анализ на содержание ртути?",
                    answer="Для анализа ртути используйте анализатор РА-915M с пиролитической приставкой ПИРО-915. Следуйте СОП: подготовка пробы → калибровка → измерение → валидация результата. Подробности в ГОСТ 26927-86.",
                    category="процедуры",
                    keywords=["ртуть", "анализ", "РА-915M", "процедура"]
                ),
                FAQEntry(
                    question="Какие нормативы содержания ртути в пищевых продуктах?",
                    answer="Согласно ТР ТС 021/2011, предельно допустимые концентрации ртути зависят от вида продукта. Рыба: 0.3-1.0 мг/кг, мясо: 0.03 мг/кг. Точные значения см. в Приложении 3 ТР ТС.",
                    category="нормативы",
                    keywords=["ртуть", "ПДК", "нормативы", "ТР ТС"]
                ),
                FAQEntry(
                    question="Требования техники безопасности при работе с ртутным анализатором",
                    answer="Обязательны: работа в вытяжном шкафу, использование СИЗ (перчатки, очки), ежемесячная проверка герметичности системы, хранение ртутных стандартов в спецшкафу. См. СОП по ТБ.",
                    category="техника безопасности",
                    keywords=["безопасность", "ртуть", "СИЗ", "вытяжка"]
                ),
                FAQEntry(
                    question="Как часто калибровать анализатор РА-915M?",
                    answer="Ежедневная проверка нуля и калибровка перед серией измерений. Полная калибровка по 5 точкам — раз в неделю или после замены компонентов. Запись в журнал обязательна.",
                    category="оборудование",
                    keywords=["калибровка", "РА-915M", "поверка"]
                ),
                FAQEntry(
                    question="Что делать при превышении ПДК ртути в образце?",
                    answer="1) Повторное измерение другой аликвоты, 2) Проверка калибровки, 3) Анализ контрольной пробы, 4) При подтверждении — документирование и уведомление руководителя, 5) Утилизация пробы согласно СОП.",
                    category="процедуры",
                    keywords=["превышение", "ПДК", "ртуть", "действия"]
                )
            ]
            self.faq_entries = default_faq
            self.save_faq()
        
        if not self.templates:
            # Дефолтные шаблоны ответов
            default_templates = [
                ResponseTemplate(
                    name="норматив_ответ",
                    template="Согласно {норматив}, {параметр} для {объект} составляет {значение}. Источник: {документ}, {раздел}.",
                    category="нормативы",
                    variables=["норматив", "параметр", "объект", "значение", "документ", "раздел"]
                ),
                ResponseTemplate(
                    name="процедура_ответ",
                    template="Процедура {название}:\n1. {шаг1}\n2. {шаг2}\n3. {шаг3}\nПодробности в {документ}.",
                    category="процедуры",
                    variables=["название", "шаг1", "шаг2", "шаг3", "документ"]
                ),
                ResponseTemplate(
                    name="оборудование_ответ",
                    template="Оборудование: {название}\nХарактеристики: {характеристики}\nПрименение: {применение}\nСм. инструкцию: {документ}.",
                    category="оборудование",
                    variables=["название", "характеристики", "применение", "документ"]
                ),
                ResponseTemplate(
                    name="техбезопасность_ответ",
                    template="⚠️ Техника безопасности:\n{правила}\nОбязательно: {сиз}\nЗапрещено: {запреты}",
                    category="техника безопасности",
                    variables=["правила", "сиз", "запреты"]
                ),
                ResponseTemplate(
                    name="недостаточно_данных",
                    template="По вашему запросу '{запрос}' недостаточно информации в загруженных документах. Попробуйте уточнить вопрос или обратитесь к документации: {рекомендации}",
                    category="системные",
                    variables=["запрос", "рекомендации"]
                )
            ]
            self.templates = {t.name: t for t in default_templates}
            self.save_templates()
    
    def _init_model(self):
        """Ленивая инициализация модели для эмбеддингов"""
        if self.model is None:
            self.model = SentenceTransformer(config.vector.model_name)
            # Создаем эмбеддинги для FAQ
            questions = [entry.question for entry in self.faq_entries]
            if questions:
                self.faq_embeddings = self.model.encode(
                    questions, 
                    normalize_embeddings=True, 
                    convert_to_numpy=True
                )
    
    def find_faq_match(self, question: str) -> Optional[FAQEntry]:
        """Ищет подходящий FAQ по семантической близости"""
        if not self.faq_entries:
            return None
        
        self._init_model()
        
        # Эмбеддинг вопроса
        q_emb = self.model.encode([question], normalize_embeddings=True, convert_to_numpy=True)
        
        # Косинусное сходство
        similarities = np.dot(self.faq_embeddings, q_emb.T).flatten()
        max_idx = int(np.argmax(similarities))
        max_sim = similarities[max_idx]
        
        # Проверка порога
        if max_sim >= config.faq.similarity_threshold:
            return self.faq_entries[max_idx]
        
        return None
    
    def get_template(self, name: str) -> Optional[ResponseTemplate]:
        """Получает шаблон по имени"""
        return self.templates.get(name)
    
    def save_faq(self):
        """Сохраняет FAQ в файл"""
        config.faq.faq_file.parent.mkdir(parents=True, exist_ok=True)
        with open(config.faq.faq_file, 'w', encoding='utf-8') as f:
            json.dump({
                "entries": [e.to_dict() for e in self.faq_entries]
            }, f, ensure_ascii=False, indent=2)
    
    def save_templates(self):
        """Сохраняет шаблоны в файл"""
        config.faq.templates_file.parent.mkdir(parents=True, exist_ok=True)
        with open(config.faq.templates_file, 'w', encoding='utf-8') as f:
            json.dump({
                "templates": [t.to_dict() for t in self.templates.values()]
            }, f, ensure_ascii=False, indent=2)
    
    def add_faq(self, entry: FAQEntry):
        """Добавляет новую запись FAQ"""
        self.faq_entries.append(entry)
        self.faq_embeddings = None  # Сбрасываем кэш эмбеддингов
        self.save_faq()
    
    def add_template(self, template: ResponseTemplate):
        """Добавляет новый шаблон"""
        self.templates[template.name] = template
        self.save_templates()
