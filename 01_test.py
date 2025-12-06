import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate

from langchain_community.chat_models import ChatLlamaCpp

# Configuración inicial
st.set_page_config(page_title="Chatbot Local", page_icon="🤖")
st.title("Chatbot local con LangChain + llama.cpp")
st.markdown(
    "Este es un *chatbot de ejemplo* construido con LangChain + Streamlit + un modelo local (llama.cpp, sin gastar tokens)."
)

with st.sidebar:
    st.header("Configuración")

    temperature = st.slider("Temperatura", 0.0, 1.0, 0.5, 0.1)

    # Ruta a tu modelo GGUF
    model_path = st.text_input(
        "Ruta del modelo GGUF",
        "/home/j/Downloads/llama-3.2-3b-instruct-q4_k_m.gguf",
    )

    n_ctx = st.slider("Contexto (tokens)", 1024, 8192, 4096, 512)

    # Crear el modelo local (llama.cpp)
    chat_model = ChatLlamaCpp(
        model_path=model_path,
        temperature=temperature,
        n_ctx=n_ctx,
        max_tokens=512,   # puedes ajustar
        streaming=True,   # importante para usar .stream()
    )

# Inicializar el historial de mensajes en session_state
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

# (Opcional) convertir historial a texto simple para el prompt
def formatear_historial(mensajes):
    lineas = []
    for m in mensajes:
        if isinstance(m, HumanMessage):
            lineas.append(f"Usuario: {m.content}")
        elif isinstance(m, AIMessage):
            lineas.append(f"Asistente: {m.content}")
    return "\n".join(lineas)

# Crear el template de prompt con comportamiento específico
prompt_template = PromptTemplate(
    input_variables=["mensaje", "historial"],
    template="""Eres un asistente útil y amigable llamado ChatBot Pro. 

Historial de conversación:
{historial}

Responde de manera clara y concisa a la siguiente pregunta del usuario: {mensaje}""",
)

# Crear cadena usando LCEL (LangChain Expression Language)
cadena = prompt_template | chat_model

# Renderizar historial existente
for msg in st.session_state.mensajes:
    if isinstance(msg, SystemMessage):
        continue  # no mostrar mensajes del sistema al usuario
    
    role = "assistant" if isinstance(msg, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(msg.content)

if st.button("🗑️ Nueva conversación"):
    st.session_state.mensajes = []
    st.rerun()

# Input de usuario
pregunta = st.chat_input("Escribe tu mensaje:")

if pregunta:
    # Mostrar y almacenar mensaje del usuario
    with st.chat_message("user"):
        st.markdown(pregunta)
    
    # Generar y mostrar respuesta del asistente
    try:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""

            historial_txt = formatear_historial(st.session_state.mensajes)

            # Streaming de la respuesta desde el modelo local
            for chunk in cadena.stream(
                {"mensaje": pregunta, "historial": historial_txt}
            ):
                # chunk ya es un AIMessage-like en LCEL
                full_response += chunk.content
                response_placeholder.markdown(full_response + "▌")
            
            response_placeholder.markdown(full_response)
        
        st.session_state.mensajes.append(HumanMessage(content=pregunta))
        st.session_state.mensajes.append(AIMessage(content=full_response))
        
    except Exception as e:
        st.error(f"Error al generar respuesta: {str(e)}")
        st.info(
            "Revisa que la ruta del modelo GGUF sea correcta y que tu Raspberry tenga suficiente RAM."
        )
