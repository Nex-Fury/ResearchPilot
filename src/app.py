
import json
from pathlib import Path

import streamlit as st

from src.rag.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="ResearchPilot",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


@st.cache_data
def load_papers():
    with open("data/papers.json", "r", encoding="utf-8") as file:
        return json.load(file)


def get_paper_id(paper):
    return (
        paper["url"]
        .rstrip("/")
        .rsplit("/", 1)[-1]
    )


def create_report(question, paper, result):
    report = f"""# ResearchPilot Research Report

## Research Paper
{paper['title']}

## Research Question
{question}

## Generated Answer

{result['answer']}

## Retrieved Sources
"""

    for source in result.get("sources", []):
        report += f"""
### Source {source['source']}

- Title: {source['title']}
- Pages: {source['pages']}
- URL: {source['url']}

**Evidence passage:**

{source['text']}

---
"""

    verification = result.get("verification", {})

    report += "\n## Claim Verification\n"

    for index, claim in enumerate(
        verification.get("claims", []), start=1
    ):
        report += f"""
### Claim {index}: {claim['claim']}

- Status: {claim['status']}
- Citations: {claim.get('citations', [])}
- Reason: {claim.get('reason', '')}
"""

    report += "\n## Verification Coverage\n"
    report += "```json\n"
    report += json.dumps(
        verification.get("coverage_check", {}),
        indent=2
    )
    report += "\n```\n"

    return report


st.title("📚 ResearchPilot")
st.caption(
    "An AI-powered research assistant for exploring academic papers."
)

st.divider()

try:
    papers = load_papers()
except Exception as error:
    st.error(f"Could not load research papers: {error}")
    st.stop()

if not papers:
    st.warning("No research papers are available.")
    st.stop()

paper_options = {
    f"{index + 1}. {paper['title']}": paper
    for index, paper in enumerate(papers)
}

st.subheader("Research Workspace")

selected_label = st.selectbox(
    "Select a research paper",
    list(paper_options.keys())
)

selected_paper = paper_options[selected_label]

with st.expander("Paper information"):
    st.write("**Title:**", selected_paper["title"])
    st.write("**Authors:**", selected_paper.get("authors", "Not available"))
    st.write("**Published:**", selected_paper.get("published", "Not available"))
    st.write("**arXiv URL:**", selected_paper["url"])

question = st.text_area(
    "Ask a question about this paper",
    placeholder="Example: What are the main recommendations of this paper?",
    height=110
)

verify = st.checkbox(
    "Verify answer claims against cited passages",
    value=True
)

if st.button("🔍 Research", type="primary", use_container_width=True):

    if not question.strip():
        st.warning("Please enter a research question.")

    else:
        try:
            with st.spinner("ResearchPilot is analysing the paper..."):

                pipeline = load_pipeline()

                result = pipeline.answer_question(
                    question=question,
                    paper_id=get_paper_id(selected_paper),
                    n_results=10,
                    verify_citations=verify
                )

                st.session_state["research_result"] = result
                st.session_state["research_question"] = question
                st.session_state["research_paper"] = selected_paper

        except Exception as error:
            st.error(f"Research failed: {error}")


result = st.session_state.get("research_result")

if result:

    st.divider()
    st.subheader("Research Answer")

    st.markdown(result["answer"])

    st.divider()
    st.subheader("Evidence and Sources")

    for source in result.get("sources", []):

        with st.expander(
            f"Source {source['source']} — Page {source['pages']}"
        ):
            st.write("**Paper:**", source["title"])
            st.write("**Chunk:**", source["chunk_index"])
            st.write("**Distance:**", round(source["distance"], 4))
            st.write("**URL:**", source["url"])
            st.markdown("**Retrieved passage:**")
            st.write(source["text"])

    verification = result.get("verification", {})

    if verification.get("skipped"):
        st.info("Claim verification was skipped.")

    elif verification.get("error"):
        st.warning(
            f"Verification error: {verification['error']}"
        )

    else:
        st.divider()
        st.subheader("Claim Verification")

        claims = verification.get("claims", [])

        supported = sum(
            claim.get("status") == "supported"
            for claim in claims
        )

        partial = sum(
            claim.get("status") == "partially_supported"
            for claim in claims
        )

        unsupported = sum(
            claim.get("status") == "unsupported"
            for claim in claims
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Supported", supported)
        col2.metric("Partially supported", partial)
        col3.metric("Unsupported", unsupported)

        for index, claim in enumerate(claims, start=1):

            with st.expander(
                f"Claim {index}: {claim.get('status', 'unknown').upper()}"
            ):
                st.write(claim.get("claim", ""))
                st.write("**Reason:**", claim.get("reason", ""))
                st.write("**Citations:**", claim.get("citations", []))
                st.write(
                    "**Pages:**",
                    claim.get("page_references", [])
                )

        coverage = verification.get("coverage_check", {})

        st.write("**Verification coverage**")
        st.json(coverage)

        if not coverage.get("complete", False):
            st.warning(
                "Some claims were not fully processed or verified. "
                "Review the individual verification results."
            )

    st.divider()

    report = create_report(
        st.session_state["research_question"],
        st.session_state["research_paper"],
        result
    )

    st.download_button(
        label="📥 Download Research Report",
        data=report,
        file_name="ResearchPilot_Report.md",
        mime="text/markdown",
        use_container_width=True
    )

st.divider()

st.caption(
    "ResearchPilot | Local AI research assistant | "
    "Powered by Ollama, Qwen3, Sentence Transformers and ChromaDB"
)
