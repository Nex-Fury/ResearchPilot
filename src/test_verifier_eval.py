
import json
from pathlib import Path

from src.rag.citation_verifier import CitationVerifier


VALID_STATUSES = {
    "supported",
    "partially_supported",
    "unsupported"
}


def aggregate_status(claims):
    """
    Combine multiple subclaim classifications
    into one classification for the original claim.
    """

    statuses = [
        claim.get("status")
        for claim in claims
        if claim.get("status") in VALID_STATUSES
    ]

    if not statuses:
        return "unsupported"

    if all(status == "supported" for status in statuses):
        return "supported"

    if all(status == "unsupported" for status in statuses):
        return "unsupported"

    return "partially_supported"


def main():

    dataset_path = Path("data/verification_eval.json")

    if not dataset_path.exists():
        print("Evaluation dataset not found:", dataset_path)
        return

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    verifier = CitationVerifier()

    results = []

    print("\nRESEARCHPILOT VERIFIER EVALUATION")
    print("=" * 60)

    for case in dataset:

        case_id = case["id"]

        claim = case["claim"]
        evidence = case["evidence"]
        expected = case["expected_status"]

        print(f"\nEvaluating case {case_id}...")

        # Construct one isolated test claim and source.
        answer = f"{claim} [SOURCE 1]"

        sources = [
            {
                "source": 1,
                "title": f"Evaluation case {case_id}",
                "pages": str(case["page"]),
                "text": evidence
            }
        ]

        try:

            verification = verifier.verify_answer(
                answer=answer,
                sources=sources
            )
            print("\nDETAILED VERIFICATION:")

            for item in verification["claims"]:

                print("\nClaim:", item["claim"])
                print("Status:", item["status"])
                print("Reason:", item["reason"])
                print("Citations:", item["citations"])

            predicted = aggregate_status(
                verification["claims"]
            )

            correct = predicted == expected

            results.append({
                "id": case_id,
                "expected": expected,
                "predicted": predicted,
                "correct": correct
            })

            print("Expected:", expected)
            print("Predicted:", predicted)
            print("Result:", "PASS" if correct else "FAIL")

        except Exception as error:

            print("Evaluation error:", error)

    # Calculate evaluation metrics.
    total = len(results)

    if total == 0:
        print("\nNo test cases were evaluated successfully.")
        return

    correct_count = sum(
        result["correct"]
        for result in results
    )

    accuracy = correct_count / total

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("Total evaluated:", total)
    print("Correct predictions:", correct_count)
    print("Incorrect predictions:", total - correct_count)
    print(f"Accuracy: {accuracy:.2%}")

    # Confusion matrix.
    labels = [
        "supported",
        "partially_supported",
        "unsupported"
    ]

    print("\nCONFUSION MATRIX")
    print("Rows = Expected | Columns = Predicted")

    print(f"{'':24}", end="")

    for label in labels:
        print(f"{label[:12]:>16}", end="")

    print()

    for actual in labels:

        print(f"{actual:24}", end="")

        for predicted_label in labels:

            count = sum(
                1
                for result in results
                if result["expected"] == actual
                and result["predicted"] == predicted_label
            )

            print(f"{count:16}", end="")

        print()

    # Save evaluation results.
    output_path = Path("data/verification_eval_results.json")

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nDetailed results saved to:", output_path)
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
