
from src.llm.llm_client import LLMClient


def main():
    ai = LLMClient()

    prompt = """
    Explain the purpose of an AI research assistant
    in 5 simple points.
    """

    answer = ai.generate_response(prompt)

    print("\nRESEARCHPILOT AI RESPONSE:\n")
    print(answer)


if __name__ == "__main__":
    main()
