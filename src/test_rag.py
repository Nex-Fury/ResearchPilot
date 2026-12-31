
import json

from src.rag.rag_pipeline import RAGPipeline

def main():

    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    paper = papers[0]

    paper_id = (
        paper["url"]
        .rstrip("/")
        .rsplit("/", 1)[-1]
    )

    question = (
        "What are the main risks associated with "
        "changing data sources in machine learning "
        "for official statistics?"
    )

    print("Loading ResearchPilot RAG system...")

    rag = RAGPipeline()

    print("\nQuestion:", question)

    result = rag.answer_question(
        question=question,
        paper_id=paper_id,
        n_results=5
    )

    print("\nRESEARCHPILOT RAG ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\nSOURCES USED")
    print("=" * 60)
    # Display claim verification results
    verification = result["verification"]

    print("\nCLAIM VERIFICATION RESULTS")
    print("=" * 60)

    for index, claim in enumerate(
        verification["claims"],
        start=1
    ):

        print(f"\nClaim {index}:")
        print(claim["claim"])

        print("Status:", claim["status"])
        print("Citations:", claim["citations"])
        print("Page references:", claim["page_references"])
        print("Reason:", claim["reason"])

    print("\nCitation verification completed!")

    for source in result["sources"]:

        print(f"\nSource: {source['source']}")
        print("Title:", source["title"])
        print("Pages:", source["pages"])
        print("Chunk:", source["chunk_index"])
        print("Distance:", round(source["distance"], 4))
        print("URL:", source["url"])

    print("\nRAG test completed!")

if __name__ == "__main__":
    main()
