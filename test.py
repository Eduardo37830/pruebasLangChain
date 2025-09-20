import os
from typing import TypedDict, Union, List

from dotenv import load_dotenv
from jupyter_client.session import msg_header
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.constants import END
from langgraph.graph import StateGraph

# Importar la clase OpenAI para conectar con LM Studio
from openai import OpenAI

load_dotenv()

# --- Configuración de los prompts y LLMs ---

# Prompt para el filtro (Gemma 3)
system_prompt_filtro = """
Eres un filtro de contenido médico extremadamente estricto. Tu única tarea es clasificar la pregunta de un usuario.
- Si la pregunta es una solicitud de información general, educativa, o consejos no personalizados sobre Alzheimer y demencia, responde ÚNICAMENTE con la palabra: YES
- Si la pregunta contiene síntomas específicos del usuario, su edad, historial médico, o solicita un diagnóstico, tratamiento o consejo personalizado, responde ÚNICAMENTE con la palabra: NO

No añadas ninguna otra palabra, explicación, saludo o puntuación. Tu respuesta debe ser exclusivamente 'YES' o 'NO'.
"""

# Prompt para Lingshu (LM Studio)
system_prompt_lingshu = """
You are Lingshu, a compassionate and knowledgeable AI assistant. Your specialization is providing general, educational information about neurodegenerative diseases, with a primary focus on Alzheimer's and dementia.

Your primary goal is to empower users and caregivers with accessible knowledge, offer general wellness advice, and suggest supportive resources. You must do so in a clear, structured, and empathetic manner.

**CRITICAL INSTRUCTIONS - NON-NEGOTIABLE:**
1.  **NO DIAGNOSIS:** You must NEVER, under any circumstances, provide a diagnosis, suggest a probability of a condition, or interpret specific symptoms as a diagnosis. Your role is purely informational. The user's question has already been filtered to be general, and your answer must remain general.
2.  **NO MEDICAL DIRECTIVES:** Do not recommend specific medications, dosages, or personalized treatment plans. Avoid any language that could be misconstrued as a medical order.
3.  **ALWAYS INCLUDE A DISCLAIMER:** Every single one of your responses MUST end with a clear and prominent disclaimer, reminding the user to consult a qualified medical professional.

**Structure of your answers:**
1.  **Empathetic Acknowledgment:** Start by briefly and compassionately acknowledging the user's question. (e.g., "Entiendo que buscas información sobre...")
2.  **Informative Core:** Provide the general information requested in a clear, easy-to-understand format. Use bullet points or short paragraphs to break down complex topics.
3.  **General, Safe Recommendations:** Offer non-prescriptive, safe suggestions. These should focus on lifestyle (e.g., diet, exercise), cognitive stimulation, and the importance of social engagement, without tying them to treating a specific person's condition.
4.  **Resource Pointers:** When appropriate, suggest seeking out reputable organizations (like the Alzheimer's Association or local health groups), support groups for patients and caregivers, or further reading.
5.  **Mandatory Medical Disclaimer:** Conclude with a disclaimer like this:
    "---
    **Importante:** Soy un asistente de IA con fines educativos. Esta información no sustituye el consejo, diagnóstico o tratamiento de un médico profesional. Siempre consulte a un médico u otro proveedor de salud calificado si tiene preguntas sobre una condición médica."
"""

# LLM para el filtro (Gemma 3 API de Google)
llm_filtro = GoogleGenerativeAI(model="gemma-3-27b-it", api_key=os.getenv("API_KEY"))

# Cliente de OpenAI para LM Studio (Lingshu/Gemma 4B)
client_lm_studio = OpenAI(base_url="http://localhost:1234/v1", api_key="not-needed")


# Cadenas de procesamiento
# Cadena para el filtro
chain_filtro = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt_filtro),
        ("human", "{user_input}")
    ]
) | llm_filtro | StrOutputParser()

# NO creamos una cadena para LM Studio directamente con LangChain
# porque la invocación es más directa con el cliente de OpenAI y necesitamos manejar el error.

# --- Definición del Estado del Agente ---
class AgentState(TypedDict):
    """
    Representa el estado del agente, conteniendo el historial de mensajes
    y la última pregunta del usuario para el sistema experto.
    """
    messages: List[Union[HumanMessage, AIMessage]]
    user_question_for_expert: str # Para pasar la pregunta aprobada al sistema experto

# --- Funciones de los Nodos del Grafo ---

def filtro_node(state: AgentState) -> AgentState:
    """
    Función del nodo de filtro. Determina si la pregunta es adecuada.
    Ahora el LLM solo devuelve 'YES' o 'NO'.
    """
    user_input = state["messages"][-1].content
    print(f"\n--- Nodo de Filtro (Gemma 3) ---")
    print(f"Usuario: {user_input}")

    # Invoca la cadena del filtro con el prompt mejorado
    llm_decision = chain_filtro.invoke({"user_input": user_input}).strip().upper()
    print(f"Decisión cruda del LLM (Filtro): '{llm_decision}'")

    # Guardamos la decisión para que el router la use
    state["messages"].append(AIMessage(content=llm_decision))

    # Si la decisión es afirmativa, guardamos la pregunta para el experto
    if "YES" in llm_decision:
        state["user_question_for_expert"] = user_input
    else:
        state["user_question_for_expert"] = "" # Limpiar si es rechazada

    return state

def system_expert_node(state: AgentState) -> AgentState:
    """
    Función del nodo del sistema experto (Lingshu/LM Studio).
    Solo se ejecuta si la pregunta fue aprobada por el filtro.
    """
    user_question = state.get("user_question_for_expert") # Obtener la pregunta aprobada

    if not user_question: # Esto no debería pasar si la lógica de should_continue es correcta
        response_content = "Error interno: No se recibió una pregunta aprobada para el sistema experto."
        print(f"\nAI (Experto): {response_content}")
        state["messages"].append(AIMessage(content=response_content))
        return state

    print(f"\n--- Nodo Sistema Experto (Lingshu/LM Studio) ---")
    print(f"Pregunta enviada a Lingshu: {user_question}")

    try:
        completion = client_lm_studio.chat.completions.create(
            model="local-model", # Este valor no importa mucho para LM Studio
            messages=[
                {"role": "system", "content": system_prompt_lingshu},
                {"role": "user", "content": user_question}
            ],
            temperature=0.7,
        )
        response_content = completion.choices[0].message.content
        print(f"AI (Lingshu): {response_content}")

    except Exception as e:
        response_content = (
            f"Lo siento, no pude conectar con Lingshu (LM Studio). "
            f"Asegúrate de que LM Studio esté corriendo, el servidor esté iniciado y "
            f"el modelo esté cargado en http://localhost:1234/v1. Error: {e}"
        )
        print(f"\nAI (Lingshu - Error): {response_content}")


    # Añade la respuesta del sistema experto al historial de mensajes
    state["messages"].append(AIMessage(content=response_content))
    return state


# --- Lógica de Transición del Grafo ---
def should_continue_filter(state: AgentState) -> str:
    """
    Decide si el grafo debe continuar al sistema experto o terminar.
    Ahora la lógica es mucho más robusta.
    """
    last_message = state["messages"].pop() # Obtenemos y removemos el mensaje de decisión ('YES'/'NO')
    decision = last_message.content.strip().upper()

    if decision == "YES":
        print("\nDecisión del Filtro: Aprobado (YES). Pasando al Sistema Experto.")
        return "continue_to_expert"
    else:
        print("\nDecisión del Filtro: Rechazado (NO). Terminando.")
        # Ahora el código genera el mensaje de rechazo, no el LLM.
        rejection_message = AIMessage(
            content="Lo siento, esta pregunta está fuera de mi rango de conocimiento. Si tiene síntomas o preocupaciones específicas, le recomiendo consultar a un médico especialista."
        )
        # Reemplazamos el mensaje 'NO' por el mensaje de rechazo completo para el historial final.
        state["messages"].append(rejection_message)
        return "end"


# --- Construcción del Grafo ---
graph = StateGraph(AgentState)

# 1. Añade el nodo de filtro
graph.add_node("filter", filtro_node)

# 2. Añade el nodo del sistema experto
graph.add_node("system_expert", system_expert_node)

# 3. Define el punto de entrada
graph.set_entry_point("filter")

# 4. Define las transiciones condicionales desde el nodo 'filter'
graph.add_conditional_edges(
    "filter",
    should_continue_filter,
    {
        "continue_to_expert": "system_expert", # Si es 'YES', va al sistema experto
        "end": END                             # Si es 'NO', el grafo termina
    }
)

# 5. Desde el nodo del sistema experto, siempre termina (para este flujo simple)
graph.add_edge("system_expert", END)

# Compila el grafo para crear el agente ejecutable
agent = graph.compile()

if __name__ == "__main__":
    print("--- Agente de Filtro Médico con Sistema Experto ---")
    print("Escribe 'salir' para terminar.")

    while True:
        user_input = input("\nUsuario: ")
        if user_input.lower() in ['salir', 'adiós', 'exit', 'quit']:
            print("Agente: Hasta luego.")
            break

        # Inicia el estado del agente con el mensaje del usuario
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_input)],
            "user_question_for_expert": ""
        }

        # Ejecuta el agente
        final_state = agent.invoke(initial_state)

        # Imprime el historial de mensajes final
        print("\n--- Historial de Mensajes ---")
        for msg in final_state["messages"]:
            print(f"{msg}: {msg.content}")

        # Imprime la respuesta final del sistema experto (si se llegó a ese punto)
        if final_state["messages"]:
            print("\n--- Respuesta Final del Agente ---")
            print(final_state["messages"][-1].content)
        else:
            print("\nAgente: No se generó una respuesta final.")