
import json
from pathlib import Path

from src.ingestion.arxiv_client import ArxivClient


def main():

    topic = input("Enter your research topic: ").strip()

    if not topic:
        print("Please enter a topic.")
        return

    print("\nSearching arXiv...")

    client = ArxivClient()

    papers = client.search_papers(topic, max_results=5)

    if not papers:
        print("No papers found.")
        return

    Path("data").mkdir(exist_ok=True)

    with open("data/papers.json", "w", encoding="utf-8") as file:
        json.dump(papers, file, indent=4, ensure_ascii=False)

    print(f"\nSuccessfully retrieved {len(papers)} papers!")

    for paper in papers:
        print("\nTitle:", paper["title"])
        print("Authors:", ", ".join(paper["authors"]))

    print("\nPapers saved to data/papers.json")


if __name__ == "__main__":
    main()
