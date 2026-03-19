"""
Motor de Decisiones — reglas de negocio para canal y horario de contacto.

En producción, los datos del cliente se obtendrían de la Internal API
(GraphQL) de Tienda Pago para tener el historial completo antes de decidir.
Por ahora recibimos el perfil directamente en el request.
"""

from models import (
    CollectionTriggerRequest,
    ChannelType,
    MoraLevel,
    HistoryProfile,
)


def decide_channel_and_time(
    request: CollectionTriggerRequest,
) -> tuple[ChannelType, str, str]:
    """
    Determina canal, franja horaria y mensaje descriptivo.

    Reglas principales:
    - Mora 1.x -> WhatsApp mañana (reminder suave)
    - Mora 2 -> WhatsApp mañana
    - Mora 3 -> depende del perfil
    - Mora 4/5 -> ElevenLabs tarde
    """

    mora = request.mora_level
    profile = request.history_profile

    # Moras bajas (Baby 1 y 2): WhatsApp en la mañana
    if mora in (MoraLevel.LEVEL_1_1, MoraLevel.LEVEL_1_2):
        return (
            ChannelType.WHATSAPP,
            "09:00-12:00",
            f"Mora {mora.value}: recordatorio amigable por WhatsApp. "
            f"Perfil: {profile.value}.",
        )

    if mora == MoraLevel.LEVEL_2:
        return (
            ChannelType.WHATSAPP,
            "09:00-12:00",
            f"Mora {mora.value}: WhatsApp con urgencia moderada ({profile.value}).",
        )

    # Mora 3: acá importa el historial
    if mora == MoraLevel.LEVEL_3:
        if profile == HistoryProfile.GOOD_PAYER:
            # Buen pagador -> le damos el beneficio de la duda
            return (
                ChannelType.WHATSAPP,
                "09:00-12:00",
                f"Mora {mora.value}: buen pagador, se mantiene WhatsApp.",
            )
        elif profile == HistoryProfile.BAD_PAYER:
            return (
                ChannelType.ELEVENLABS,
                "15:00-18:00",
                f"Mora {mora.value}: mal pagador, escala a voz ElevenLabs.",
            )
        else:
            return (
                ChannelType.SMS,
                "12:00-15:00",
                f"Mora {mora.value}: pagador regular, contacto por SMS.",
            )

    # Moras 4 y 5: llamada de voz directa
    if mora in (MoraLevel.LEVEL_4, MoraLevel.LEVEL_5):
        urgency = "severa" if mora == MoraLevel.LEVEL_4 else "crítica (pre-legal)"
        return (
            ChannelType.ELEVENLABS,
            "15:00-18:00",
            f"Mora {mora.value} ({urgency}): llamada ElevenLabs programada. "
            f"Perfil: {profile.value}.",
        )

    # Fallback defensivo
    return (
        ChannelType.SMS,
        "12:00-15:00",
        f"Fallback SMS para mora {mora.value}.",
    )
