
from ollama import chat
import json

schema = {
    "type": "object",
    "properties": {
        "message": {"type": "string"},
        "status": {
            "type": "string",
            "enum": ["success", "failure"]
        }
    },
    "required": ["message", "status"]
}

response = chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": (
                "Return a JSON object with message "
                "'ResearchPilot is ready' and status 'success'. "
                "Follow the provided schema."
            )
        }
    ],
    format=schema,
    options={"temperature": 0}
)

result = json.loads(response.message.content)

print("STRUCTURED OUTPUT TEST")
print(result)
print("\nStructured JSON working!")
