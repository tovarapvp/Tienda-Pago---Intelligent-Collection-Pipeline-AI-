"""Modelos Pydantic para el Pipeline de Cobranza."""

from enum import Enum
from datetime import datetime

from pydantic import BaseModel, Field


class MoraLevel(str, Enum):
    """Niveles de mora (1.1 y 1.2 son Baby 1 y Baby 2)."""
    LEVEL_1_1 = "1.1"
    LEVEL_1_2 = "1.2"
    LEVEL_2   = "2"
    LEVEL_3   = "3"
    LEVEL_4   = "4"
    LEVEL_5   = "5"


class HistoryProfile(str, Enum):
    GOOD_PAYER    = "good_payer"
    REGULAR_PAYER = "regular_payer"
    BAD_PAYER     = "bad_payer"


class ChannelType(str, Enum):
    WHATSAPP   = "whatsapp"
    SMS        = "sms"
    ELEVENLABS = "elevenlabs"


class CollectionTriggerRequest(BaseModel):
    """Payload para disparar una acción de cobranza."""
    client_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Identificador único del cliente",
        examples=["CLI-00421"],
    )
    mora_level: MoraLevel = Field(
        ...,
        description="Nivel de mora del cliente",
        examples=["1.1"],
    )
    debt_amount: float = Field(
        ...,
        gt=0,
        description="Monto adeudado en PEN (soles)",
        examples=[1500.50],
    )
    history_profile: HistoryProfile = Field(
        ...,
        description="Perfil de historial de pago",
        examples=["good_payer"],
    )


class CollectionTriggerResponse(BaseModel):
    idempotency_key: str
    client_id: str
    recommended_channel: ChannelType
    recommended_time_slot: str
    mora_level: MoraLevel
    debt_amount: float
    message: str
    processed_at: datetime = Field(default_factory=datetime.utcnow)


class CollectionPreviewResponse(BaseModel):
    client_id: str
    recommended_channel: ChannelType
    recommended_time_slot: str
    mora_level: MoraLevel
    generated_message: str
    mora_tone: str
    max_length: int
    policies_used: int
