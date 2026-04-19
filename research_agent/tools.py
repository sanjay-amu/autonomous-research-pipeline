from __future__ import annotations

import os
import textwrap
from datetime import datetime, timedelta, timezone

import arxiv
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from tavily import TavilyClient


class ArxivSearchInput(BaseModel):
    research_topic: str = Field(..., description="The research topic to search for.")
    max_results: int = Field(
        default=8,
        description="The maximum number of recent papers to return.",
        ge=3,
        le=15,
    )


class ArxivSearchTool(BaseTool):
    name: str = "arxiv_recent_paper_search"
    description: str = (
        "Searches ArXiv for recent papers on a research topic and returns concise "
        "metadata, abstracts, and likely limitations inferred from the abstract."
    )
    args_schema: type[BaseModel] = ArxivSearchInput

    def _run(self, research_topic: str, max_results: int = 8) -> str:
        cutoff = datetime.now(timezone.utc) - timedelta(days=730)
        search = arxiv.Search(
            query=research_topic,
            max_results=max_results * 3,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )

        records: list[str] = []
        for result in arxiv.Client().results(search):
            published = result.published
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            if published < cutoff:
                continue

            abstract = " ".join(result.summary.split())
            records.append(
                textwrap.dedent(
                    f"""
                    Title: {result.title}
                    Published: {published.date().isoformat()}
                    Authors: {", ".join(author.name for author in result.authors[:6])}
                    Primary Category: {result.primary_category}
                    PDF: {result.pdf_url}
                    Abstract: {abstract}
                    Inferred Limitations: Inspect whether the abstract leaves open questions on production scaling, latency, evaluation realism, security, privacy, or deployment constraints.
                    """
                ).strip()
            )
            if len(records) >= max_results:
                break

        if not records:
            return (
                "No ArXiv papers from the last 24 months were found for that topic. "
                "Broaden the topic or use adjacent systems keywords."
            )

        return "\n\n---\n\n".join(records)


class TavilySearchInput(BaseModel):
    query: str = Field(..., description="The web research query to search.")
    max_results: int = Field(
        default=5,
        description="The maximum number of web results to return.",
        ge=3,
        le=10,
    )


class TavilySearchTool(BaseTool):
    name: str = "tavily_research_search"
    description: str = (
        "Searches the web for research context, technical discussions, and industry "
        "needs related to the topic. Use this to contrast academic work with practice."
    )
    args_schema: type[BaseModel] = TavilySearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return (
                "Tavily API key is not configured. Continue using ArXiv results only "
                "and explicitly state that external web context was unavailable."
            )

        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            topic="general",
            search_depth="advanced",
            max_results=max_results,
            include_answer=True,
            include_raw_content=False,
        )
        answer = response.get("answer") or "No direct answer returned."
        results = response.get("results", [])
        if not results:
            return f"Tavily summary: {answer}"

        items = []
        for item in results:
            items.append(
                textwrap.dedent(
                    f"""
                    Title: {item.get("title", "Untitled")}
                    URL: {item.get("url", "")}
                    Snippet: {" ".join((item.get("content") or "").split())}
                    """
                ).strip()
            )

        return f"Tavily summary: {answer}\n\n" + "\n\n---\n\n".join(items)


def build_research_tools() -> list[BaseTool]:
    return [ArxivSearchTool(), TavilySearchTool()]

