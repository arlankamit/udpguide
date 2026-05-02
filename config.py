# config.py - Расширенная конфигурация системы
from pathlib import Path
from pydantic import BaseModel
from datetime import timedelta

# Базовые директории
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SOURCE_DIR = DATA_DIR / "source"
INDEX_DIR = DATA_DIR / "index"
LOGS_DIR = DATA_DIR / "logs"
FAQ_DIR = DATA_DIR / "faq"
TEMPLATES_DIR = DATA_DIR / "templates"

# Создаем необходимые директории
for d in [INDEX_DIR, SOURCE_DIR, LOGS_DIR, FAQ_DIR, TEMPLATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


class SecuritySettings(BaseModel):
    """Настройки безопасности и ограничений"""
    # Запрещенные темы вне лабораторного контекста
    forbidden_topics: list[str] = [
        "политика", "религия", "личная информация",
        "финансовые советы", "медицинские диагнозы"
    ]
    # Разрешенные категории запросов
    allowed_categories: list[str] = [
        "инструкции", "нормативы", "оборудование", 
        "процедуры", "техника безопасности", "ГОСТ", "ТР ТС"
    ]
    max_question_length: int = 500
    min_question_length: int = 3
    
    model_config = {"protected_namespaces": ()}


class RateLimitSettings(BaseModel):
    """Rate-limiting для защиты от перегрузки"""
    max_requests_per_minute: int = 10
    max_requests_per_hour: int = 100
    max_concurrent_requests: int = 5
    request_timeout_seconds: int = 120
    
    model_config = {"protected_namespaces": ()}


class LLMMonitoringSettings(BaseModel):
    """Настройки мониторинга LLM"""
    health_check_interval_seconds: int = 60
    max_response_time_seconds: int = 120
    max_retries: int = 3
    retry_delay_seconds: int = 2
    fallback_enabled: bool = True
    
    model_config = {"protected_namespaces": ()}


class FAQSettings(BaseModel):
    """Настройки FAQ и шаблонов"""
    faq_file: Path = FAQ_DIR / "faq.json"
    templates_file: Path = TEMPLATES_DIR / "response_templates.json"
    similarity_threshold: float = 0.85  # порог для FAQ-матчинга
    
    model_config = {"protected_namespaces": ()}


class LoggingSettings(BaseModel):
    """Настройки логирования и аналитики"""
    log_queries: bool = True
    log_file: Path = LOGS_DIR / "queries.log"
    analytics_file: Path = LOGS_DIR / "analytics.json"
    retention_days: int = 90
    
    model_config = {"protected_namespaces": ()}


class VectorSettings(BaseModel):
    """Настройки векторного поиска"""
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_chars: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    
    model_config = {"protected_namespaces": ()}


class SystemConfig(BaseModel):
    """Общая конфигурация системы"""
    security: SecuritySettings = SecuritySettings()
    rate_limit: RateLimitSettings = RateLimitSettings()
    llm_monitoring: LLMMonitoringSettings = LLMMonitoringSettings()
    faq: FAQSettings = FAQSettings()
    logging: LoggingSettings = LoggingSettings()
    vector: VectorSettings = VectorSettings()
    
    model_config = {"protected_namespaces": ()}


# Глобальный экземпляр конфигурации
config = SystemConfig()
