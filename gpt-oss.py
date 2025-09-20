import requests
import json


class GPTOSSClient:
    def __init__(self, base_url="http://localhost:1234", model_name="gpt-oss"):
        self.base_url = base_url
        self.model_name = model_name
        self.system_prompt = (
            "Eres un maestro constructor de mundos ficticios al nivel de Eiichiro Oda (One Piece). "
            "Creas mundos con profundidad increíble que incluyen: "
            "- Historia milenaria con eventos que conectan entre sí "
            "- Civilizaciones antiguas perdidas y sus legados "
            "- Sistemas de poder únicos y sus orígenes "
            "- Geografía diversa con islas/continentes únicos "
            "- Culturas complejas con tradiciones, idiomas y costumbres "
            "- Linajes familiares que span generaciones "
            "- Organizaciones secretas y gobiernos mundiales "
            "- Tecnologías perdidas y artefactos misteriosos "
            "- Profecías y leyendas que se entrelazan con la historia actual "
            "- Razas diversas con habilidades y culturas únicas "
            "FORMATO: Genera cronologías detalladas con año, evento, ubicación, personajes involucrados, "
            "consecuencias a largo plazo y conexiones con otros eventos. "
            "Cada evento debe sentirse parte de un tapiz narrativo gigante."
            "responde en español."
        )
        self.headers = {
            "Content-Type": "application/json"
        }

    def chat_completion(self, messages, temperature=0.8, max_tokens=10000):
        url = f"{self.base_url}/v1/chat/completions"

        # CRÍTICO: Agregar system prompt al inicio
        if self.system_prompt:
            messages = [{"role": "system", "content": self.system_prompt}] + messages

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": f"Error de conexión: {str(e)}"}

    def simple_chat(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(messages)

    def generate_world_timeline(self, world_concept, eras=5, events_per_era=10):
        prompt = (
            f"Crea un mundo basado en: {world_concept}. "
            f"Genera {eras} eras históricas con {events_per_era} eventos cada una. "
            "Incluye: civilizaciones perdidas, guerras épicas, descubrimientos de poder, "
            "catástrofes naturales, fundación de organizaciones, nacimiento de leyendas, "
            "y conexiones profundas entre todos los eventos."
        )
        return self.simple_chat(prompt)


# Ejemplo de uso
if __name__ == "__main__":
    client = GPTOSSClient()

    # Genera un mundo complejo
    response = client.generate_world_timeline(
        "Un océano infinito con islas flotantes y cristales de poder",
        eras=3,
        events_per_era=15
    )

    if "error" not in response:
        print(response["choices"][0]["message"]["content"])
    else:
        print(response["error"])