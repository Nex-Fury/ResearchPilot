
import json

from src.agents.paper_analyzer import PaperAnalyzer


def main():

    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    if not papers:
        print("No research papers found.")
        return

    paper = papers[0]

    analyzer = PaperAnalyzer()

    analysis = analyzer.analyze_paper(
        title=paper["title"],
        abstract=paper["summary"]
    )

    print("\nRESEARCHPILOT PAPER ANALYSIS")
    print("=" * 60)
    print("TITLE:", paper["title"])
    print("=" * 60)
    print(analysis)


if __name__ == "__main__":
    main()
