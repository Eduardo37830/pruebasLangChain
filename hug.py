from openai import OpenAI

# Apuntar el cliente de OpenAI a nuestro servidor local de LM Studio
client = OpenAI(base_url="http://localhost:1234/v1", api_key="not-needed")

# La pregunta que quieres hacerle al modelo
prompt = "A 65-year-old male presents with chest pain. What are the potential differential diagnoses?"

print("Enviando pregunta al modelo en LM Studio...")

try:
    completion = client.chat.completions.create(
      model="local-model", # Este valor no importa cuando usas LM Studio
      messages=[
        {"role": "system", "content": "You are a helpful medical AI assistant named Lingshu."},
        {"role": "user", "content": prompt}
      ],
      temperature=0.7,
    )

    # Imprime solo la respuesta del modelo
    print("\n--- Respuesta de Lingshu ---")
    print(completion.choices[0].message.content)

except Exception as e:
    print(f"\nError: No se pudo conectar con el servidor de LM Studio.")
    print("Asegúrate de que LM Studio esté corriendo y que el servidor esté iniciado.")