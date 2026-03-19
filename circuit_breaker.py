"""
Circuit Breaker para proteger integraciones externas (ElevenLabs, WhatsApp).

Implementado con pybreaker — librería estándar para Python (thread-safe,
con sistema de listeners para emitir métricas a DataDog/Prometheus).
"""

from __future__ import annotations

import os
import random
import logging
from dataclasses import dataclass
from typing import Any, Callable

import pybreaker

logger = logging.getLogger(__name__)


@dataclass
class CircuitMetrics:
    """Contadores agregados que pybreaker no trackea por defecto."""
    total_calls: int = 0
    total_failures: int = 0
    total_fallbacks: int = 0


class _MetricsListener(pybreaker.CircuitBreakerListener):
    """Pega eventos de pybreaker a CircuitMetrics + logs."""

    def __init__(self, metrics: CircuitMetrics) -> None:
        self.metrics = metrics

    def before_call(self, cb, func, *args, **kwargs):  # noqa: ANN001
        self.metrics.total_calls += 1

    def failure(self, cb, exc):  # noqa: ANN001
        self.metrics.total_failures += 1
        logger.error(f"[CB:{cb.name}] Fallo: {exc}")

    def state_change(self, cb, old_state, new_state):  # noqa: ANN001
        logger.warning(
            f"[CB:{cb.name}] Estado: {old_state.name} -> {new_state.name}"
        )


def _build_breaker(
    name: str, fail_max: int, reset_timeout: int
) -> tuple[pybreaker.CircuitBreaker, CircuitMetrics]:
    metrics = CircuitMetrics()
    breaker = pybreaker.CircuitBreaker(
        fail_max=fail_max,
        reset_timeout=reset_timeout,
        name=name,
        listeners=[_MetricsListener(metrics)],
    )
    return breaker, metrics


# --- Instancias ---

elevenlabs_breaker, elevenlabs_metrics = _build_breaker(
    name="elevenlabs", fail_max=3, reset_timeout=30,
)
whatsapp_breaker, whatsapp_metrics = _build_breaker(
    name="whatsapp", fail_max=5, reset_timeout=60,
)


def get_breaker_metrics(
    breaker: pybreaker.CircuitBreaker, metrics: CircuitMetrics
) -> dict[str, Any]:
    """Estado actual + contadores agregados (para /circuit-breaker/metrics)."""
    return {
        "name": breaker.name,
        "state": breaker.current_state,
        "failure_count": breaker.fail_counter,
        "failure_threshold": breaker.fail_max,
        "recovery_timeout_seconds": breaker.reset_timeout,
        "total_calls": metrics.total_calls,
        "total_failures": metrics.total_failures,
        "total_fallbacks": metrics.total_fallbacks,
    }


# --- Funciones de envío (mocks) ---
# SIMULATE_FAILURES=true hace que ElevenLabs y WhatsApp fallen aleatoriamente
# para poder probar el circuit breaker en demo.
SIMULATE_FAILURES = os.getenv("SIMULATE_FAILURES", "true").lower() == "true"
ELEVENLABS_FAILURE_RATE = float(os.getenv("ELEVENLABS_FAILURE_RATE", "0.4"))
WHATSAPP_FAILURE_RATE = float(os.getenv("WHATSAPP_FAILURE_RATE", "0.2"))


def send_via_elevenlabs(message: str, client_id: str) -> dict:
    """Simula envío de llamada de voz via ElevenLabs."""
    if SIMULATE_FAILURES and random.random() < ELEVENLABS_FAILURE_RATE:
        raise ConnectionError(f"ElevenLabs API timeout para {client_id}")
    logger.info(f"[ElevenLabs] Generando voz para {client_id}")
    return {
        "provider": "elevenlabs",
        "status": "delivered",
        "client_id": client_id,
        "message_preview": message[:50] + "...",
    }


def send_via_sms(message: str, client_id: str) -> dict:
    logger.info(f"[SMS] Enviando a {client_id}")
    return {
        "provider": "sms",
        "status": "delivered",
        "client_id": client_id,
        "message_preview": message[:50] + "...",
    }


def send_via_whatsapp(message: str, client_id: str) -> dict:
    if SIMULATE_FAILURES and random.random() < WHATSAPP_FAILURE_RATE:
        raise ConnectionError(f"WhatsApp API error para {client_id}")
    logger.info(f"[WhatsApp] Enviando a {client_id}")
    return {
        "provider": "whatsapp",
        "status": "delivered",
        "client_id": client_id,
        "message_preview": message[:50] + "...",
    }


def _call_with_fallback(
    breaker: pybreaker.CircuitBreaker,
    metrics: CircuitMetrics,
    primary: Callable[..., dict],
    *,
    message: str,
    client_id: str,
) -> dict[str, Any]:
    """Llama primary protegido por el CB. Cualquier fallo (incluido circuito abierto)
    cae a SMS."""
    try:
        result = breaker.call(primary, message=message, client_id=client_id)
        return {
            "result": result,
            "circuit_state": breaker.current_state,
            "used_fallback": False,
            "channel_used": breaker.name,
        }
    except (pybreaker.CircuitBreakerError, Exception) as exc:
        metrics.total_fallbacks += 1
        logger.warning(f"[CB:{breaker.name}] Fallback a SMS ({exc})")
        result = send_via_sms(message=message, client_id=client_id)
        return {
            "result": result,
            "circuit_state": breaker.current_state,
            "used_fallback": True,
            "channel_used": "sms_fallback",
        }


def send_message_with_resilience(channel: str, message: str, client_id: str) -> dict:
    """Envía por el canal indicado, con CB y fallback a SMS."""
    if channel == "elevenlabs":
        return _call_with_fallback(
            elevenlabs_breaker,
            elevenlabs_metrics,
            send_via_elevenlabs,
            message=message,
            client_id=client_id,
        )

    if channel == "whatsapp":
        return _call_with_fallback(
            whatsapp_breaker,
            whatsapp_metrics,
            send_via_whatsapp,
            message=message,
            client_id=client_id,
        )

    # SMS es el último recurso, no necesita CB
    result = send_via_sms(message=message, client_id=client_id)
    return {
        "result": result,
        "circuit_state": "n/a",
        "used_fallback": False,
        "channel_used": "sms",
    }
