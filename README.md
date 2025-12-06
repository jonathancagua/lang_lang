# lang_lang (sin tokens)

Este repositorio contiene mis pruebas para usar **modelos Llama en local** (vía `llama.cpp`) junto con **LangChain** y **Runnables**, sin depender de APIs de pago (OpenAI, etc.).

La idea general:

- Correr un **modelo Llama 3.2 3B Instruct** (u otro GGUF ligero) en local.
- Usar **LangChain (LCEL / Runnables)** para construir pipelines reutilizables.
- Hacer tareas como **resumen de texto** y **análisis de sentimiento**.
- Poder procesar **lotes de textos** sin gastar tokens.

---

## ¿Qué hace el proyecto ahora mismo?

### 1. Modelo local con `llama-cpp-python`

En el entorno `venv-llama` se usa:

- [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python)  
- Un modelo tipo **Llama 3.2 3B Instruct GGUF** (o similar), por ejemplo:

`Llama-3.2-3B-Instruct-Q4_K_M.gguf`

Este modelo se carga con:

```python
from langchain_community.chat_models import ChatLlamaCpp

llm = ChatLlamaCpp(
    model_path="/ruta/a/tu/modelo.gguf",
    temperature=0.0,
    n_ctx=2048,
    max_tokens=256,
)
