
import re

import chromadb
from pathlib import Path


class VectorStore:

    # Strong signals that a chunk belongs to a bibliography/reference section.
    REFERENCE_HEADING = re.compile(
        r"(?im)^\s*(?:references|bibliography|literature cited)\s*:?\s*$"
    )
    REFERENCE_MARKS = re.compile(
        r"doi\.org/|\bdoi:\s*10\.|\barXiv:\d"
        # Journal volume, page range, and year (including page suffixes such as e19).
        r"|\b\d{1,3},\s*(?:e?\d+)(?:\s*[-–]\s*\d+)?(?:\.[A-Za-z0-9]+)?\s*\((?:19|20)\d{2}\)"
        r"|\b(?:19|20)\d{2};\s*\d+(?:\(\d+\))?:\s*e?\d+",
        re.IGNORECASE,
    )
    NUMBERED_REFERENCE_ENTRY = re.compile(
        r"(?:^|(?<=[.!?])\s+)\d{1,3}\.\s+[A-Z][A-Za-z'’`-]+(?:,|\s+et\s+al\b)",
        re.MULTILINE,
    )

    STOPWORDS = frozenset(
        "the a an of in on for to and or is are was were be what which who how "
        "does do did this that these those paper authors study with their its "
        "it as by from about".split()
    )

    @classmethod
    def is_reference_text(cls, text):
        text = str(text or "")
        if not text.strip():
            return False
        if cls.REFERENCE_HEADING.search(text):
            return True

        marks = len(cls.REFERENCE_MARKS.findall(text))
        numbered_entries = len(cls.NUMBERED_REFERENCE_ENTRY.findall(text))

        # Bibliography chunks often start mid-list and therefore lack the
        # "References" heading. Two distinct journal/DOI markers in a compact
        # chunk, or multiple numbered entries, are a useful additional signal.
        compact_reference_density = marks >= 2 and marks >= len(text) / 500
        numbered_bibliography = (
            len(text) >= 250
            and numbered_entries >= 3
        ) or (
            len(text) >= 250
            and numbered_entries >= 2
            and marks >= 1
        )
        return compact_reference_density or numbered_bibliography

    @classmethod
    def _terms(cls, text):
        words = re.findall(r"[a-z]+|\d+", text.lower())
        return {w for w in words if w not in cls.STOPWORDS}

    def _rank(self, question, documents, distances):
        """Order candidates by vector distance, with a small keyword bonus."""
        terms = self._terms(question or "")
        labels = re.findall(r"\b(?:box|table|figure)\s+\d+", (question or "").lower())

        def score(i):
            value = distances[i]
            if terms:
                value -= 0.15 * len(terms & self._terms(documents[i])) / len(terms)
            if any(re.search(rf"{label}\b", documents[i].lower()) for label in labels):
                value -= 0.10
            return value

        return sorted(range(len(documents)), key=score)

    def __init__(
        self,
        persist_directory="data/chroma_db",
        collection_name="research_papers"
    ):

        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )

    def index_chunks(
        self,
        chunks,
        embeddings,
        paper,
        chunk_pages=None
    ):

        if not chunks:
            raise ValueError("No chunks provided")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )
        if chunk_pages is not None and len(chunk_pages) != len(chunks):
            raise ValueError("Number of page numbers must match chunks")

        paper_url = paper.get("url", "")
        paper_id = paper_url.rstrip("/").rsplit("/", 1)[-1]

        if not paper_id:
            raise ValueError("Paper URL is missing or invalid")

        # Remove previous chunks for this paper.
        # This prevents outdated chunks after re-indexing.
        self.collection.delete(
            where={"paper_id": paper_id}
        )

        ids = [
            f"{paper_id}_chunk_{i}"
            for i in range(len(chunks))
        ]

        metadatas = []

        for i in range(len(chunks)):

            metadata = {
                "paper_id": paper_id,
                "title": paper.get("title", "Unknown"),
                "authors": ", ".join(paper.get("authors", [])),
                "published": paper.get("published", ""),
                "url": paper_url,
                "chunk_index": i
            }

            if chunk_pages is not None:
                metadata["page_number"] = int(chunk_pages[i])

            metadatas.append(metadata)

        embedding_values = (
            embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        )
        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embedding_values,
            metadatas=metadatas
        )

        return len(chunks)

    
    def search(
        self,
        query_embedding,
        n_results=3,
        paper_id=None,
        context_window=1,
        query_text=None,
        include_references=False
    ):
        if not isinstance(n_results, int) or isinstance(n_results, bool) or n_results < 1:
            raise ValueError("n_results must be a positive integer")
        if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 0:
            raise ValueError("context_window must be a non-negative integer")

        total_count = self.collection.count()
        if total_count == 0:
            return []

        query_arguments = {
            "query_embeddings": [
                query_embedding.tolist()
                if hasattr(query_embedding, "tolist")
                else query_embedding
            ],
            "include": ["documents", "metadatas", "distances"],
        }
        if paper_id:
            query_arguments["where"] = {"paper_id": paper_id}

        # Search progressively deeper if bibliography filtering or overlapping
        # neighbour windows leave fewer than the requested number of results.
        candidate_limit = min(max(n_results * 4, n_results), total_count)
        while True:
            query_arguments["n_results"] = candidate_limit
            results = self.collection.query(**query_arguments)

            documents = results["documents"][0] or []
            metadatas = results["metadatas"][0] or []
            distances = results["distances"][0] or []

            matches = []
            used_ids = set()  # each chunk may appear in only one SOURCE

            for i in self._rank(query_text, documents, distances):
                if len(matches) >= n_results:
                    break

                document = documents[i]
                metadata = metadatas[i] or {}
                current_paper_id = metadata.get("paper_id")
                if not current_paper_id or "chunk_index" not in metadata:
                    continue

                current_index = int(metadata["chunk_index"])
                hit_id = f"{current_paper_id}_chunk_{current_index}"

                if hit_id in used_ids:
                    continue
                if not include_references and self.is_reference_text(document):
                    continue

                neighbour_ids = [
                    f"{current_paper_id}_chunk_{index}"
                    for index in range(
                        max(0, current_index - context_window),
                        current_index + context_window + 1
                    )
                ]

                neighbour_data = self.collection.get(
                    ids=neighbour_ids,
                    include=["documents", "metadatas"]
                )
                neighbour_map = {
                    chunk_id: (chunk_text, chunk_metadata)
                    for chunk_id, chunk_text, chunk_metadata in zip(
                        neighbour_data.get("ids", []),
                        neighbour_data.get("documents", []),
                        neighbour_data.get("metadatas", [])
                    )
                }

                context_parts = []
                context_pages = set()
                for chunk_id in neighbour_ids:
                    if chunk_id not in neighbour_map or chunk_id in used_ids:
                        continue

                    chunk_text, chunk_metadata = neighbour_map[chunk_id]
                    if not include_references and self.is_reference_text(chunk_text):
                        continue

                    used_ids.add(chunk_id)
                    page_number = chunk_metadata.get("page_number")
                    if page_number is not None:
                        context_pages.add(int(page_number))

                    context_parts.append(
                        f"[PDF PAGE {page_number} | CHUNK "
                        f"{chunk_metadata.get('chunk_index', 'unknown')}]\n\n{chunk_text}"
                    )

                # The primary hit should always remain in the context. This guard
                # also avoids returning an empty SOURCE if a neighbour filter wins.
                if not context_parts:
                    continue

                matches.append({
                    "text": document,
                    "context_text": "\n\n".join(context_parts),
                    "context_pages": sorted(context_pages),
                    "metadata": metadata,
                    "distance": distances[i],
                })

            if len(matches) >= n_results or candidate_limit >= total_count:
                return matches

            next_limit = min(total_count, candidate_limit * 2)
            if next_limit == candidate_limit:
                return matches
            candidate_limit = next_limit

