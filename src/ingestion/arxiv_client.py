
import httpx
import xml.etree.ElementTree as ET


class ArxivClient:

    BASE_URL = "https://export.arxiv.org/api/query"

    NAMESPACE = {
        "atom": "http://www.w3.org/2005/Atom"
    }

    def search_papers(self, topic, max_results=5):

        params = {
            "search_query": f"all:{topic}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending"
        }

        response = httpx.get(
            self.BASE_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        root = ET.fromstring(response.text)

        papers = []

        for entry in root.findall("atom:entry", self.NAMESPACE):

            title = entry.findtext(
                "atom:title", "", self.NAMESPACE
            )

            summary = entry.findtext(
                "atom:summary", "", self.NAMESPACE
            )

            published = entry.findtext(
                "atom:published", "", self.NAMESPACE
            )

            paper_id = entry.findtext(
                "atom:id", "", self.NAMESPACE
            )

            authors = [
                author.findtext(
                    "atom:name", "", self.NAMESPACE
                )
                for author in entry.findall(
                    "atom:author", self.NAMESPACE
                )
            ]

            papers.append({
                "title": " ".join(title.split()),
                "authors": authors,
                "summary": " ".join(summary.split()),
                "published": published,
                "url": paper_id
            })

        return papers
