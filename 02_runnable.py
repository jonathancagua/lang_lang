from typing import Dict, Any
import json

from langchain_core.runnables import RunnableLambda
from langchain_community.chat_models import ChatLlamaCpp

# =========================
# 1. Configuración del modelo local (llama.cpp)
# =========================
llm = ChatLlamaCpp(
    model_path="/home/j/Downloads/llama-3.2-3b-instruct-q4_k_m.gguf",  
    temperature=0.0,
    n_ctx=2048,
    max_tokens=256,
)


# =========================
# 2. Preprocesador: limpia texto
# =========================
def preprocess_text(text: str) -> str:
    """
    Limpia el texto eliminando espacios extras y limita la longitud a 500 caracteres.
    """
    return text.strip()[:500]


# =========================
# 3. Generación de resumen
# =========================
def generate_summary(text: str) -> str:
    """
    Genera un resumen conciso del texto usando el modelo local.
    """
    prompt = f"Resume en una sola oración, en español claro, el siguiente texto:\n\n{text}"
    response = llm.invoke(prompt)
    return response.content


# =========================
# 4. Análisis de sentimiento (JSON)
# =========================
def analyze_sentiment(text: str) -> Dict[str, Any]:
    """
    Analiza el sentimiento del texto y devuelve un dict con:
    {
      "sentimiento": "positivo|negativo|neutro",
      "razon": "explicación breve"
    }
    """
    prompt = f"""Analiza el sentimiento del siguiente texto.
Responde ÚNICAMENTE en formato JSON válido:
{{"sentimiento": "positivo|negativo|neutro", "razon": "justificación breve"}}

Texto: {text}
"""
    response = llm.invoke(prompt)

    try:
        data = json.loads(response.content)
        # Validación mínima
        if "sentimiento" not in data or "razon" not in data:
            raise ValueError("Faltan campos en el JSON")
        return data
    except Exception:
        return {
            "sentimiento": "neutro",
            "razon": "Error en análisis (JSON inválido o formato incorrecto)"
        }


# =========================
# 5. Fusión de resultados
# =========================
def merge_results(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Combina el resumen y el análisis de sentimiento en un solo dict.
    Espera un dict con:
      {
        "resumen": <str>,
        "sentimiento_data": {"sentimiento": ..., "razon": ...}
      }
    """
    return {
        "resumen": data["resumen"],
        "sentimiento": data["sentimiento_data"]["sentimiento"],
        "razon": data["sentimiento_data"]["razon"],
    }


# =========================
# 6. Pipeline completo SECUENCIAL
# =========================
def full_pipeline(text: str) -> Dict[str, Any]:
    """
    Ejecuta todo el flujo:
      1) preprocesar texto
      2) generar resumen
      3) analizar sentimiento
      4) combinar resultados
    """
    text_proc = preprocess_text(text)
    resumen = generate_summary(text_proc)
    sentimiento_data = analyze_sentiment(text_proc)

    return merge_results({
        "resumen": resumen,
        "sentimiento_data": sentimiento_data,
    })


# Empaquetamos el pipeline como un Runnable (por si quieres integrarlo en LangChain/Streamlit)
chain = RunnableLambda(full_pipeline)


# =========================
# 7. Ejemplo de uso directo
# =========================
if __name__ == "__main__":
    texto = (
        "Estoy muy contento con el resultado de mi proyecto, "
        "aunque fue un poco cansado llegar hasta aquí."
    )

    resultado = chain.invoke(texto)
    print("Resultado del pipeline:")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
