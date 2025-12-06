from langchain_core.runnables import RunnableLambda
from langchain_community.chat_models import ChatLlamaCpp
import json

# =========================
# Configuración del modelo local (llama.cpp)
# =========================
llm = ChatLlamaCpp(
    model_path="/home/j/Downloads/llama-3.2-3b-instruct-q4_k_m.gguf", 
    temperature=0.0,
    n_ctx=2048,
    max_tokens=256,
)

# Preprocesador: limpia espacios y limita a 500 caracteres
def preprocess_text(text: str) -> str:
    """Limpia el texto eliminando espacios extras y limitando longitud"""
    return text.strip()[:500]

# Generación de resumen
def generate_summary(text: str) -> str:
    """Genera un resumen conciso del texto"""
    prompt = f"Resume en una sola oración, en español claro: {text}"
    response = llm.invoke(prompt)
    return response.content

# Análisis de sentimiento con formato JSON
def analyze_sentiment(text: str) -> dict:
    """Analiza el sentimiento y devuelve resultado estructurado"""
    prompt = f"""Analiza el sentimiento del siguiente texto.
Responde ÚNICAMENTE en formato JSON válido:
{{"sentimiento": "positivo|negativo|neutro", "razon": "justificación breve"}}

Texto: {text}
"""
    response = llm.invoke(prompt)
    try:
        return json.loads(response.content)
    except json.JSONDecodeError:
        return {"sentimiento": "neutro", "razon": "Error en análisis (JSON inválido)"}

# Combinación de resultados
def merge_results(data: dict) -> dict:
    """Combina los resultados de ambas ramas en un formato unificado"""
    return {
        "resumen": data["resumen"],
        "sentimiento": data["sentimiento_data"]["sentimiento"],
        "razon": data["sentimiento_data"]["razon"],
    }

# Pipeline completo SECUENCIAL para un texto
def full_pipeline(text: str) -> dict:
    text_proc = preprocess_text(text)
    resumen = generate_summary(text_proc)
    sentimiento_data = analyze_sentiment(text_proc)
    return merge_results({
        "resumen": resumen,
        "sentimiento_data": sentimiento_data,
    })

# Empaquetar como Runnable
chain = RunnableLambda(full_pipeline)

# =========================
# Lote de ejemplos
# =========================
reviews_batch = [
    "Excelente producto, muy satisfecho con la compra",
    "Terrible calidad, no lo recomiendo para nada",
    "Está bien, cumple su función básica pero nada especial"
]

#
resultado_batch = [chain.invoke(r) for r in reviews_batch]
print("Resultado batch (for loop):")
print(resultado_batch)

#
safe_chain = chain.with_config({"max_concurrency": 1})
resultado_batch_2 = safe_chain.batch(reviews_batch)
print("Resultado batch (Runnable.batch sin concurrencia):")
print(resultado_batch_2)