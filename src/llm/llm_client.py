
from ollama import chat


class LLMClient:

    def __init__(self, model="qwen3:4b"):
        self.model = model

    def generate_response(self, prompt: str) -> str:

        response = chat(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response.message.content

    def generate_structured_response(
        self,
        prompt: str,
        schema: dict
    ) -> str:

        response = chat(
            model=self.model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            format=schema,
            options={"temperature": 0}
        )

        return response.message.content
