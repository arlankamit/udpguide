# middleware.py - Middleware для rate-limiting и мониторинга
from __future__ import annotations

import time
import asyncio
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, Deque
from contextlib import asynccontextmanager

from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware

from config import config


class RateLimiter:
    """Rate limiter с защитой от DDoS и перегрузки"""
    
    def __init__(self):
        # Счетчики запросов по IP: {ip: deque(timestamps)}
        self.requests_per_minute: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=100))
        self.requests_per_hour: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=200))
        self.concurrent_requests: Dict[str, int] = defaultdict(int)
        
    def _clean_old_timestamps(self, timestamps: Deque[float], window_seconds: int):
        """Удаляет устаревшие метки времени"""
        now = time.time()
        while timestamps and timestamps[0] < now - window_seconds:
            timestamps.popleft()
    
    async def check_rate_limit(self, client_ip: str) -> bool:
        """Проверяет лимиты для клиента"""
        now = time.time()
        
        # Проверка минутного лимита
        minute_requests = self.requests_per_minute[client_ip]
        self._clean_old_timestamps(minute_requests, 60)
        if len(minute_requests) >= config.rate_limit.max_requests_per_minute:
            return False
        
        # Проверка часового лимита
        hour_requests = self.requests_per_hour[client_ip]
        self._clean_old_timestamps(hour_requests, 3600)
        if len(hour_requests) >= config.rate_limit.max_requests_per_hour:
            return False
        
        # Проверка конкурентных запросов
        if self.concurrent_requests[client_ip] >= config.rate_limit.max_concurrent_requests:
            return False
        
        return True
    
    def add_request(self, client_ip: str):
        """Регистрирует новый запрос"""
        now = time.time()
        self.requests_per_minute[client_ip].append(now)
        self.requests_per_hour[client_ip].append(now)
        self.concurrent_requests[client_ip] += 1
    
    def release_request(self, client_ip: str):
        """Освобождает конкурентный слот"""
        if self.concurrent_requests[client_ip] > 0:
            self.concurrent_requests[client_ip] -= 1


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Middleware для применения rate-limiting"""
    
    def __init__(self, app, rate_limiter: RateLimiter):
        super().__init__(app)
        self.rate_limiter = rate_limiter
    
    async def dispatch(self, request: Request, call_next):
        # Пропускаем health-check и статические эндпоинты
        if request.url.path in ["/health", "/files", "/doc"]:
            return await call_next(request)
        
        client_ip = request.client.host if request.client else "unknown"
        
        # Проверка лимитов
        if not await self.rate_limiter.check_rate_limit(client_ip):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Превышен лимит запросов. Попробуйте позже."
            )
        
        # Регистрация запроса
        self.rate_limiter.add_request(client_ip)
        
        try:
            response = await call_next(request)
            return response
        finally:
            self.rate_limiter.release_request(client_ip)


class LLMHealthMonitor:
    """Мониторинг состояния LLM с fallback"""
    
    def __init__(self):
        self.last_check = time.time()
        self.is_healthy = True
        self.consecutive_failures = 0
        self.response_times: Deque[float] = deque(maxlen=50)
        self.error_count = 0
        
    async def health_check(self, llm_func, test_prompt: str = "Тест") -> bool:
        """Проверка здоровья LLM"""
        try:
            start = time.time()
            # Простой тестовый запрос
            await asyncio.wait_for(
                asyncio.to_thread(llm_func, test_prompt),
                timeout=config.llm_monitoring.max_response_time_seconds
            )
            elapsed = time.time() - start
            
            self.response_times.append(elapsed)
            self.consecutive_failures = 0
            self.is_healthy = True
            self.last_check = time.time()
            return True
            
        except asyncio.TimeoutError:
            self.consecutive_failures += 1
            self.error_count += 1
            if self.consecutive_failures >= 3:
                self.is_healthy = False
            return False
        except Exception:
            self.consecutive_failures += 1
            self.error_count += 1
            if self.consecutive_failures >= 3:
                self.is_healthy = False
            return False
    
    def get_avg_response_time(self) -> float:
        """Средняя время ответа LLM"""
        if not self.response_times:
            return 0.0
        return sum(self.response_times) / len(self.response_times)
    
    def should_use_fallback(self) -> bool:
        """Нужно ли использовать fallback"""
        if not config.llm_monitoring.fallback_enabled:
            return False
        return not self.is_healthy or self.consecutive_failures >= 2


@asynccontextmanager
async def timeout_context(seconds: int):
    """Context manager для таймаута операций"""
    try:
        async with asyncio.timeout(seconds):
            yield
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Превышено время ожидания ответа от LLM"
        )
