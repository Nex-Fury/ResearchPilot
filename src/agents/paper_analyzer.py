
from src.llm.llm_client import LLMClient


class PaperAnalyzer:

    def __init__(self):
        self.ai = LLMClient()

    def analyze_paper(self, title: str, abstract: str) -> str:

        prompt = f"""
You are an academic research paper analyst.

Analyze the following research paper using ONLY
the information provided.

TITLE:
{title}

ABSTRACT:
{abstract}

Provide the analysis in these sections:

1. Research Problem
2. Research Objective
3. Methodology
4. Key Findings
5. Limitations

Important:
- Do not invent information.
- If something is not mentioned, say "Not specified in the abstract".
- Use clear academic language.
- Distinguish reported findings from your interpretation.
"""

        return self.ai.generate_response(prompt)
