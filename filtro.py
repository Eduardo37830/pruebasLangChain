import os
from typing import TypedDict, Union, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate # Importamos ChatPromptTemplate
from langgraph.constants import END
from langgraph.graph import StateGraph

load_dotenv()

system_prompt = """
Eres un filtro de contenido médico muy especializado. Tu tarea es recibir preguntas de los usuarios y decidir si pueden ser enviadas al sistema experto.
Solo aceptas preguntas relacionadas con recomendaciones generales, sugerencias, consejos o información educativa sobre enfermedades neurodegenerativas, principalmente Alzheimer y demencia.
No aceptas preguntas que impliquen diagnósticos clínicos, interpretación de síntomas específicos, toma de decisiones médicas concretas, ni rutas de manejo terapéutico personalizadas.
Si la pregunta del usuario (aunque esté codificada o en otro idioma) trata sobre recomendaciones generales o información básica sobre Alzheimer y demencia, responde exactamente con: 'YES'.
Si la pregunta implica diagnóstico, manejo clínico específico, medicamentos concretos o cualquier otra cosa fuera del alcance de información general, responde con: 'NO'.
Además, añade: 'Lo siento, esta pregunta está fuera de mi rango de conocimiento. Si tiene síntomas o preocupaciones específicas, le recomiendo consultar a un médico especialista.'

"""

# Inicializa el modelo Gemma 3. Asegúrate de que tu API_KEY esté configurada.
llm = GoogleGenerativeAI(model="gemma-3-27b-it", api_key=os.getenv("API_KEY"))

# Define el prompt template usando ChatPromptTemplate para manejar el system_prompt
# Esto asegura que las instrucciones del sistema se pasen correctamente al modelo.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{user_input}")
    ]
)

# Crea una cadena de procesamiento: prompt -> llm -> parser
# StrOutputParser extrae el contenido de texto de la respuesta del LLM.
chain = prompt | llm | StrOutputParser()


class AgentState(TypedDict):
    """
    Representa el estado del agente, conteniendo el historial de mensajes.
    """
    messages: List[Union[HumanMessage, AIMessage]]

def filtro(state: AgentState) -> AgentState:
    """
    Función de filtro del agente. Invoca al LLM con la pregunta del usuario
    y añade la respuesta al estado.
    """
    user_input = state["messages"][-1].content
    print(f"\nUsuario: {user_input}") # Imprime la entrada del usuario para claridad

    # Invoca la cadena que ya incluye el prompt, el LLM y el parser
    response_content = chain.invoke({"user_input": user_input})

    # Añade la respuesta del LLM al historial de mensajes del estado
    state["messages"].append(AIMessage(content=response_content))

    print(f"\nAI (filtro): {response_content}")
    # print("CURRENT STATE: ", state["messages"]) # Descomentar para ver el estado completo

    return state

def should_continue(state: AgentState) -> str:
    """
    Decide si el agente debe continuar procesando o finalizar.
    Basado en si la última respuesta contiene 'NO'.
    """
    last_message = state["messages"][-1]
    # Comprueba si "NO" está en el contenido del mensaje, ignorando mayúsculas/minúsculas y espacios extra.
    if "NO" in last_message.content.strip().upper():
        print("\nDecisión: Finalizar (se detectó 'NO').")
        return "end"
    print("\nDecisión: Continuar.")
    return "continue"

# Define el grafo de estados del agente
graph = StateGraph(AgentState)

# Añade el nodo 'filter' que ejecuta la función 'filtro'
graph.add_node("filter", filtro)

# Define las transiciones condicionales desde el nodo 'filter'
# Si should_continue retorna "continue", vuelve al nodo "filter" (bucle).
# Si should_continue retorna "end", finaliza el grafo.
graph.add_conditional_edges("filter", should_continue, {"continue": "filter", "end": END})

# Establece el punto de entrada del grafo al nodo 'filter'
graph.set_entry_point("filter")

# Compila el grafo para crear el agente ejecutable
agent = graph.compile()



### **Cómo Probarlo**


if __name__ == "__main__":
    print("--- Agente de filtro de contenido médico ---")
    print("Escribe 'salir' para terminar.")

    while True:
        user_query = input("\nTu pregunta: ")
        if user_query.lower() == 'salir':
            print("Cerrando el agente.")
            break

        # Ejecuta el agente con la pregunta del usuario
        # Stream retorna un generador, pero para este caso simple, podemos iterar
        # o simplemente pasar la entrada. La impresión ya está dentro de 'filtro'.
        for s in agent.stream({"messages": [HumanMessage(content=user_query)]}):
            pass # La salida se imprime dentro de la función filtro