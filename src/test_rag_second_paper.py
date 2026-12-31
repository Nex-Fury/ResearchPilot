import json

from src.rag.rag_pipeline import RAGPipeline


def main():

    # Load paper metadata
    with open("data/papers.json", "r", encoding="utf-8") as file:
        papers = json.load(file)

    paper = papers[1]

    paper_id = (
        paper["url"]
        .rstrip("/")
        .rsplit("/", 1)[-1]
    )

    question = (
        "What recommendations does this paper provide "
        "for validating supervised machine learning "
        "models in biology?"
    )

    print("\nRESEARCHPILOT - SECOND PAPER RAG TEST")
    print("=" * 60)

    print("Paper:", paper["title"])
    print("Paper ID:", paper_id)
    print("\nQuestion:", question)

    # Initialize RAG
    rag = RAGPipeline()

    # Retrieve only from the second paper
    result = rag.answer_question(
        question=question,
        paper_id=paper_id,
        n_results=10,
        verify_citations=True
    )

    print("\nGENERATED ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\nSOURCES USED")
    print("=" * 60)

    for source in result["sources"]:

        print("\nSource:", source["source"])
        print("Title:", source["title"])
        print("Page:", source["pages"])
        print("Chunk:", source["chunk_index"])
        print("Distance:", round(source["distance"], 4))

        print("\nRetrieved passage:")
        print(source["text"][:1000])

        print("-" * 60)

    # Display claim verification
    print("\nCLAIM VERIFICATION")
    print("=" * 60)

    verification = result["verification"]

    if verification.get("skipped"):

        print("Verification skipped for retrieval inspection.")

    elif verification.get("error"):

        print("Verification error:", verification["error"])

    else:

        claims = verification.get("claims", [])

        if not claims:
            print("No claims were returned by the verifier.")

        for index, claim in enumerate(claims, start=1):

            print(f"\nClaim {index}: {claim.get('claim', 'N/A')}")
            print("Status:", claim.get("status", "N/A"))
            print("Reason:", claim.get("reason", "N/A"))
            print("Citations:", claim.get("citations", []))
            print("Page references:", claim.get("page_references", []))

        # Display verification coverage ONCE, outside the loop
        print("\nVERIFICATION COVERAGE")
        print("=" * 60)

        coverage = verification.get("coverage_check", {})

        print(
            "Answer claim units:",
            coverage.get("claim_units_found", 0)
        )

        print(
            "Citation-bearing units:",
            coverage.get("citation_bearing_units", 0)
        )

        print(
            "Claims processed:",
            coverage.get("claims_processed", 0)
        )

        print(
            "Claims reviewed against evidence:",
            coverage.get("claims_reviewed_against_evidence", 0)
        )

        print(
            "Claims missing citations:",
            coverage.get("claims_missing_citations", 0)
        )

        print(
            "Claims with invalid citations:",
            coverage.get("claims_with_invalid_citations", 0)
        )

        print(
            "Verification failures:",
            coverage.get("verification_failures", 0)
        )

        print(
            "Coverage complete:",
            coverage.get("complete", False)
        )
        if verification.get("coverage_warning"):
            print(verification["coverage_warning"])

    print("\nSecond paper RAG test completed!")


if __name__ == "__main__":
    main()