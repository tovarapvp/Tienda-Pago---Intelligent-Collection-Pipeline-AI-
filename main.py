"""
API principal del Pipeline de Cobranza Inteligente — Tienda Pago.
"""

import logging
from datetime import datetime
from typing import Dict

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, status

from models import (
    CollectionTriggerRequest,
    CollectionTriggerResponse,
    CollectionPreviewResponse,
)
from decision_engine import decide_channel_and_time
from circuit_breaker import (
    send_message_with_resilience,
    elevenlabs_breaker,
    elevenlabs_metrics,
    whatsapp_breaker,
    whatsapp_metrics,
    get_breaker_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="Pipeline de Cobranza Inteligente",
    description=(
        "API para orquestar acciones de cobranza inteligente. "
        "Determina el canal óptimo y horario ideal basándose en reglas "
        "de negocio y perfil del deudor."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# Idempotencia en memoria — en prod usar Redis con TTL
_idempotency_store: Dict[str, CollectionTriggerResponse] = {}


def _process_collection_in_background(
    client_id: str,
    mora_level: str,
    debt_amount: float,
    history_profile: str,
    channel: str,
    idempotency_key: str,
) -> None:
    """Genera el mensaje con IA y lo envía por el canal decidido."""
    logger.info(
        f"[BG] Procesando cliente={client_id}, mora={mora_level}, canal={channel}"
    )

    # Generar mensaje con IA
    try:
        from ai_engine import generate_collection_message

        ai_result = generate_collection_message({
            "client_id": client_id,
            "debt_amount": debt_amount,
            "mora_level": mora_level,
            "history_profile": history_profile,
            "channel": channel,
        })
        generated_message = ai_result["message"]
        logger.info(f"[BG] Mensaje generado ({len(generated_message)} chars)")

    except Exception as exc:
        logger.warning(f"[BG] Motor de IA no disponible ({exc}), usando template")
        generated_message = (
            f"Tienda Pago: Hola, tienes un pago pendiente de S/{debt_amount:.2f}. "
            f"Regulariza tu situación en https://tiendapago.pe/pagar"
        )

    # Enviar con circuit breaker
    try:
        send_result = send_message_with_resilience(
            channel=channel,
            message=generated_message,
            client_id=client_id,
        )
        logger.info(
            f"[BG] Enviado por {send_result['channel_used']} "
            f"(fallback={send_result['used_fallback']})"
        )
    except Exception as exc:
        logger.error(f"[BG] Error enviando a {client_id}: {exc}")


# ==== Endpoints ====

@app.get("/health", tags=["Infra"])
async def health_check() -> dict:
    return {
        "status": "healthy",
        "service": "collection-pipeline",
        "version": "2.0.0",
    }


@app.get("/api/v1/circuit-breaker/metrics", tags=["Infra"])
async def get_circuit_breaker_metrics() -> dict:
    """Estado actual de los circuit breakers."""
    return {
        "elevenlabs": get_breaker_metrics(elevenlabs_breaker, elevenlabs_metrics),
        "whatsapp": get_breaker_metrics(whatsapp_breaker, whatsapp_metrics),
    }


@app.post(
    "/api/v1/collections/preview",
    response_model=CollectionPreviewResponse,
    tags=["Cobranza"],
    summary="Preview del mensaje generado por IA",
    responses={
        200: {"description": "Mensaje generado"},
        503: {"description": "Motor de IA no disponible"},
    },
)
async def preview_collection_message(
    payload: CollectionTriggerRequest,
) -> CollectionPreviewResponse:
    """Genera y retorna el mensaje de forma síncrona (para QA y demo)."""
    channel, time_slot, _ = decide_channel_and_time(payload)

    try:
        from ai_engine import generate_collection_message

        ai_result = generate_collection_message({
            "client_id": payload.client_id,
            "debt_amount": payload.debt_amount,
            "mora_level": payload.mora_level.value,
            "history_profile": payload.history_profile.value,
            "channel": channel.value,
        })

        return CollectionPreviewResponse(
            client_id=payload.client_id,
            recommended_channel=channel,
            recommended_time_slot=time_slot,
            mora_level=payload.mora_level,
            generated_message=ai_result["message"],
            mora_tone=ai_result["mora_tone"],
            max_length=ai_result["max_length"],
            policies_used=ai_result["policies_used"],
        )
    except Exception as exc:
        logger.error(f"[Preview] Motor de IA no disponible: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Motor de IA no disponible: {exc}",
        )


@app.post(
    "/api/v1/collections/trigger",
    response_model=CollectionTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Cobranza"],
    summary="Dispara una acción de cobranza",
    responses={
        202: {"description": "Aceptado, se procesa en background"},
        200: {"description": "Ya procesado (idempotente)"},
        422: {"description": "Error de validación"},
    },
)
async def trigger_collection(
    payload: CollectionTriggerRequest,
    background_tasks: BackgroundTasks,
    x_idempotency_key: str = Header(
        ...,
        alias="X-Idempotency-Key",
        description="Clave única para idempotencia (UUID v4)",
        examples=["550e8400-e29b-41d4-a716-446655440000"],
    ),
) -> CollectionTriggerResponse:
    """
    Recibe datos del deudor, determina canal y horario, y programa
    la generación + envío en background.
    """

    # Si ya se procesó, devolver cacheado
    if x_idempotency_key in _idempotency_store:
        logger.info(f"[Idempotencia] Key {x_idempotency_key[:8]}... ya existe")
        return _idempotency_store[x_idempotency_key]

    channel, time_slot, message = decide_channel_and_time(payload)

    response = CollectionTriggerResponse(
        idempotency_key=x_idempotency_key,
        client_id=payload.client_id,
        recommended_channel=channel,
        recommended_time_slot=time_slot,
        mora_level=payload.mora_level,
        debt_amount=payload.debt_amount,
        message=message,
        processed_at=datetime.utcnow(),
    )

    _idempotency_store[x_idempotency_key] = response

    background_tasks.add_task(
        _process_collection_in_background,
        client_id=payload.client_id,
        mora_level=payload.mora_level.value,
        debt_amount=payload.debt_amount,
        history_profile=payload.history_profile.value,
        channel=channel.value,
        idempotency_key=x_idempotency_key,
    )

    logger.info(
        f"[Trigger] cliente={payload.client_id} canal={channel.value} "
        f"mora={payload.mora_level.value}"
    )

    return response
