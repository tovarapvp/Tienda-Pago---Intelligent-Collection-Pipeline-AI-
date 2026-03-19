# Pipeline de Cobranza Inteligente — Tienda Pago

Servicio que orquesta acciones de cobranza inteligente: determina el canal
óptimo (WhatsApp, SMS, ElevenLabs), el horario ideal y genera mensajes
personalizados usando IA según el nivel de mora y perfil del cliente.

## Requisitos

- Python 3.11+
- [Ollama](https://ollama.com/) con el modelo `llama3` descargado

```bash
# Instalar Ollama y descargar el modelo
ollama pull llama3
```

## Instalación

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
# Asegurarse de que Ollama esté corriendo
ollama serve

# Levantar el servidor
uvicorn main:app --host 0.0.0.0 --port 8000
```

Abrir http://localhost:8000/docs para ver la documentación interactiva.

## Ejecución con Docker

```bash
docker-compose up --build
```

## Configuración

El LLM se configura por variables de entorno:

| Variable | Default | Opciones |
|----------|---------|----------|
| `LLM_PROVIDER` | `ollama` | `ollama`, `google` |
| `LLM_MODEL` | `llama3` | Cualquier modelo del provider |
| `EMBEDDING_MODEL` | `llama3` | Modelo para embeddings |

Para usar Google Gemini en vez de Ollama:

```bash
export LLM_PROVIDER=google
export LLM_MODEL=gemini-1.5-flash
export EMBEDDING_MODEL=text-embedding-004
export GOOGLE_API_KEY=tu_api_key
```

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| `POST` | `/api/v1/collections/trigger` | Dispara acción de cobranza (async) |
| `POST` | `/api/v1/collections/preview` | Preview del mensaje generado por IA |
| `GET` | `/api/v1/circuit-breaker/metrics` | Estado de los circuit breakers |
| `GET` | `/health` | Health check |

## Ejemplo de uso

```bash
# Trigger de cobranza
curl -X POST http://localhost:8000/api/v1/collections/trigger \
  -H "Content-Type: application/json" \
  -H "X-Idempotency-Key: $(uuidgen)" \
  -d '{
    "client_id": "CLI-00421",
    "mora_level": "1.1",
    "debt_amount": 350.00,
    "history_profile": "good_payer"
  }'

# Preview del mensaje IA (síncrono)
curl -X POST http://localhost:8000/api/v1/collections/preview \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": "CLI-00421",
    "mora_level": "1.1",
    "debt_amount": 350.00,
    "history_profile": "good_payer"
  }'
```

## Estructura

```
├── main.py               # API FastAPI, endpoints y background tasks
├── models.py             # Modelos Pydantic y enums del dominio
├── decision_engine.py    # Motor de decisiones (reglas de negocio)
├── ai_engine.py          # Motor de IA (LangChain + ChromaDB)
├── circuit_breaker.py    # Circuit Breaker con fallback a SMS
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```
