"""
Motor de IA para generación de mensajes de cobranza personalizados.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings


# Corpus de políticas de cobranza (simulado).
POLICY_DOCUMENTS: list[str] = [
    (
        "Política de Contacto Inicial: Para clientes en mora nivel 1 (Baby 1), "
        "el primer contacto debe ser un recordatorio amigable dentro de las 48 horas "
        "posteriores al vencimiento. Se debe usar un tono cordial y empático, "
        "reconociendo que el atraso puede ser involuntario. Ofrecer link de pago "
        "directo. Canal preferido: WhatsApp o SMS."
    ),
    (
        "Opciones de Refinanciamiento: Para deudas menores a S/500, se permite "
        "extensión de plazo de hasta 7 días sin interés adicional. Para deudas "
        "entre S/500 y S/2000, se ofrece fraccionamiento en 2-3 cuotas con "
        "interés reducido del 1.5% mensual. Para deudas mayores a S/2000, "
        "se requiere evaluación del comité de crédito y se puede ofrecer "
        "reestructuración hasta en 6 cuotas."
    ),
    (
        "Política de Escalamiento: Mora nivel 2 requiere segundo contacto en 72 "
        "horas. Mora nivel 3 activa llamada telefónica automatizada y notificación "
        "formal por email. Mora nivel 4 inicia proceso de cobranza prejudicial "
        "con aviso de reporte a centrales de riesgo. Mora nivel 5 activa "
        "transferencia a área legal para inicio de proceso de recuperación."
    ),
    (
        "Guía de Tono de Comunicación: Para mora Baby 1 (nivel 1.1 y 1.2), "
        "usar tono amigable y comprensivo: 'Sabemos que a veces un pago se pasa, "
        "estamos aquí para ayudarte'. Para mora nivel 2-3, tono profesional y "
        "directo: 'Es importante regularizar tu situación para mantener tu "
        "historial'. Para mora nivel 4-5, tono firme y urgente: 'Tu cuenta "
        "requiere atención inmediata para evitar acciones adicionales'."
    ),
    (
        "Política de Horarios de Contacto: Los mensajes de texto (SMS/WhatsApp) "
        "se pueden enviar de lunes a sábado entre 8:00 AM y 8:00 PM. Las llamadas "
        "telefónicas solo se realizan de lunes a viernes entre 9:00 AM y 6:00 PM. "
        "Está prohibido contactar en domingos y feriados nacionales. Para mora "
        "nivel 5, se permite contacto en sábados hasta las 2:00 PM."
    ),
    (
        "Programa de Descuentos por Pronto Pago: Clientes que paguen el total "
        "adeudado dentro de las 24 horas de recibir la notificación obtienen "
        "condonación del 100% de intereses moratorios. Pago dentro de 48 horas: "
        "condonación del 50% de intereses. Pago dentro de 7 días: condonación "
        "del 25% de intereses. Estos beneficios aplican solo una vez por "
        "trimestre por cliente."
    ),
    (
        "Restricciones Legales y Compliance: Toda comunicación debe incluir "
        "identificación clara de Tienda Pago como emisor. No se permite "
        "lenguaje amenazante, discriminatorio ni engañoso. El cliente tiene "
        "derecho a solicitar que no se le contacte por un canal específico. "
        "Se debe ofrecer siempre la opción de hablar con un asesor humano. "
        "Cumplimiento con la Ley de Protección de Datos Personales (Ley 29733)."
    ),
]


### ChromaDB

CHROMA_PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "chroma_db"
)
CHROMA_COLLECTION_NAME = "tiendapago_policies"


### LLM y Embeddings (configurable por env vars)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "llama3")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "llama3")


def _create_llm():
    """Crea la instancia del LLM según el provider configurado."""
    if LLM_PROVIDER == "google":
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=0.7,
            max_tokens=350,
        )
    if LLM_PROVIDER == "ollama":
        return ChatOllama(
            model=LLM_MODEL,
            temperature=0.7,
            num_predict=350,
        )
    raise ValueError(f"LLM_PROVIDER '{LLM_PROVIDER}' no soportado.")


def _get_embeddings():
    """Crea el modelo de embeddings según el provider."""
    if LLM_PROVIDER == "google":
        return GoogleGenerativeAIEmbeddings(model=f"models/{EMBEDDING_MODEL}")
    if LLM_PROVIDER == "ollama":
        return OllamaEmbeddings(model=EMBEDDING_MODEL)
    raise ValueError(f"LLM_PROVIDER '{LLM_PROVIDER}' no soportado para embeddings.")


def initialize_vector_store() -> Chroma:
    """Carga las políticas en ChromaDB."""
    embeddings = _get_embeddings()

    metadatas = [
        {"source": "policy", "topic": "contacto_inicial", "mora_relevance": "1"},
        {"source": "policy", "topic": "refinanciamiento", "mora_relevance": "all"},
        {"source": "policy", "topic": "escalamiento", "mora_relevance": "2-5"},
        {"source": "policy", "topic": "tono_comunicacion", "mora_relevance": "all"},
        {"source": "policy", "topic": "horarios_contacto", "mora_relevance": "all"},
        {"source": "policy", "topic": "descuentos_pronto_pago", "mora_relevance": "all"},
        {"source": "policy", "topic": "restricciones_legales", "mora_relevance": "all"},
    ]

    return Chroma.from_texts(
        texts=POLICY_DOCUMENTS,
        embedding=embeddings,
        metadatas=metadatas,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
    )


# ---- Prompt de "Corina" ----

CORINA_SYSTEM_PROMPT = """\
Eres Corina, asistente financiera de Tienda Pago. Tu misión es ayudar a \
clientes a regularizar su situación de pago.

REGLAS:
1. SIEMPRE preséntate como "Corina de Tienda Pago".
2. El mensaje DEBE caber en {max_length} caracteres.
3. INCLUYE siempre una acción concreta (link, número, plazo).
4. NUNCA uses lenguaje amenazante ni discriminatorio.
5. CUMPLE con la Ley 29733 de Protección de Datos.
6. Si aplica, menciona opciones de refinanciamiento o compromiso de pago.

TONO REQUERIDO: {mora_tone}

POLÍTICAS VIGENTES (usa SOLO esta información):
{context}
"""

CORINA_USER_PROMPT = """\
Genera un mensaje de cobranza para este cliente:
- Nombre/ID: {client_id}
- Deuda: S/{debt_amount}
- Nivel de mora: {mora_level}
- Perfil: {history_profile}
- Canal de envío: {channel}

Escribe SOLO el mensaje final, sin explicaciones ni metadata.\
"""

TONE_MAP: dict[str, str] = {
    "1.1": (
        "MUY EMPÁTICO y cálido. Trata al cliente como alguien que simplemente "
        "olvidó pagar. Usa lenguaje amigable, ofrece ayuda genuina. "
        "Ejemplo de energía: 'Hola, ¿todo bien? Solo queríamos recordarte...'"
    ),
    "1.2": (
        "EMPÁTICO pero con leve recordatorio de importancia. Reconoce que "
        "puede ser un olvido, pero menciona beneficios de pagar pronto."
    ),
    "2": (
        "PROFESIONAL y directo. Sin ser frío, comunica la importancia de "
        "regularizar. Menciona opciones de fraccionamiento disponibles."
    ),
    "3": (
        "FIRME y resolutivo. Transmite urgencia moderada. Ofrece última "
        "oportunidad de refinanciamiento antes de escalar."
    ),
    "4": (
        "FIRME y URGENTE. Comunica las consecuencias reales (reporte a "
        "centrales de riesgo). Ofrece una última vía de solución."
    ),
    "5": (
        "MUY FIRME y con carácter de ÚLTIMO AVISO. Menciona el inicio "
        "de proceso legal si no hay respuesta. Tono serio pero respetuoso. "
        "Ofrece contacto directo con un asesor para evitar acciones legales."
    ),
}

CHANNEL_MAX_LENGTH: dict[str, int] = {
    "sms": 160,
    "whatsapp": 300,
    "elevenlabs": 500,
}


# ---- Cadena: retriever -> prompt -> llm -> output ----

def _format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _build_chain(vector_store: Chroma) -> Any:
    """Arma la cadena completa de generación."""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", CORINA_SYSTEM_PROMPT),
        ("human", CORINA_USER_PROMPT),
    ])

    llm = _create_llm()

    chain = (
        {
            "context": lambda x: _format_docs(
                retriever.invoke(
                    f"cobranza mora nivel {x['mora_level']} "
                    f"deuda {x['debt_amount']} soles "
                    f"perfil {x['history_profile']}"
                )
            ),
            "client_id": lambda x: x["client_id"],
            "debt_amount": lambda x: x["debt_amount"],
            "mora_level": lambda x: x["mora_level"],
            "history_profile": lambda x: x["history_profile"],
            "channel": lambda x: x["channel"],
            "mora_tone": lambda x: TONE_MAP.get(x["mora_level"], TONE_MAP["3"]),
            "max_length": lambda x: CHANNEL_MAX_LENGTH.get(
                x["channel"], CHANNEL_MAX_LENGTH["whatsapp"]
            ),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# Cache para no reinicializar en cada request
_vector_store: Chroma | None = None
_chain: Any | None = None


def _get_chain() -> Any:
    global _vector_store, _chain
    if _chain is None:
        _vector_store = initialize_vector_store()
        _chain = _build_chain(_vector_store)
    return _chain


def generate_collection_message(client_data: dict) -> dict:
    """
    Genera un mensaje de cobranza personalizado.
    Busca políticas relevantes en la base vectorial y genera con el tono adecuado.
    """
    mora = client_data.get("mora_level", "3")
    channel = client_data.get("channel", "whatsapp")

    chain = _get_chain()

    generated_message: str = chain.invoke({
        "client_id": client_data.get("client_id", "Cliente"),
        "debt_amount": client_data.get("debt_amount", 0),
        "mora_level": mora,
        "history_profile": client_data.get("history_profile", "regular_payer"),
        "channel": channel,
    })

    return {
        "message": generated_message.strip(),
        "mora_tone": TONE_MAP.get(mora, TONE_MAP["3"]),
        "channel": channel,
        "max_length": CHANNEL_MAX_LENGTH.get(channel, 300),
        "policies_used": 3,
    }


# ---- Test rápido ----

if __name__ == "__main__":
    import json

    print("=" * 60)
    print("CASO 1: Mora Baby 1 — WhatsApp — Good Payer")
    print("=" * 60)
    r1 = generate_collection_message({
        "client_id": "CLI-00421",
        "debt_amount": 350.00,
        "mora_level": "1.1",
        "history_profile": "good_payer",
        "channel": "whatsapp",
    })
    print(json.dumps(r1, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("CASO 2: Mora 5 — ElevenLabs — Bad Payer")
    print("=" * 60)
    r2 = generate_collection_message({
        "client_id": "CLI-00892",
        "debt_amount": 4500.00,
        "mora_level": "5",
        "history_profile": "bad_payer",
        "channel": "elevenlabs",
    })
    print(json.dumps(r2, indent=2, ensure_ascii=False))
