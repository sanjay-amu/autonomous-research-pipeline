from __future__ import annotations

import textwrap

from crewai import Task


def create_scout_task(research_topic: str, scout) -> Task:
    return Task(
        description=textwrap.dedent(
            f"""
            Research topic: "{research_topic}"

            Use the available tools to find 5-10 papers from the last 24 months.
            Prioritize ArXiv results. Use Tavily only to add industry or practitioner context.

            Required output:
            - A ranked list of recent papers
            - For each paper: title, date, summary, and likely limitation or future-work angle
            - A short synthesis of recurring themes across the literature
            """
        ).strip(),
        expected_output=(
            "A structured literature summary with paper-level findings and a synthesis section."
        ),
        agent=scout,
    )


def create_analyst_task(analyst, scout_task: Task) -> Task:
    return Task(
        description=textwrap.dedent(
            """
            Read the Scout output and identify three concrete technical research gaps.

            Focus on:
            - scaling constraints
            - latency or throughput bottlenecks
            - security, privacy, isolation, or deployment realism

            Required output:
            - Three candidate gaps
            - One selected primary research void
            - A problem statement explaining why the gap matters in practice
            - A short list of research questions and measurable success criteria
            """
        ).strip(),
        expected_output=(
            "A clear problem statement with three candidate gaps and one selected research void."
        ),
        agent=analyst,
        context=[scout_task],
    )


def create_writer_task(research_topic: str, writer, scout_task: Task, analyst_task: Task) -> Task:
    return Task(
        description=textwrap.dedent(
            f"""
            Write a 1500-word research proposal draft for the topic "{research_topic}".

            Use the Analyst's primary research void as the central thesis. Output markdown only.

            Required sections:
            - Title
            - Abstract
            - Introduction
            - Related Work
            - Proposed Gap to Solve
            - Proposed Methodology
            - Evaluation Plan
            - References Notes

            Writing constraints:
            - Use formal academic tone
            - Make the methodology concrete and technically credible
            - Include LaTeX math notation where useful
            - Mention assumptions and risks
            - Avoid fabricated citations; refer to papers by title if unsure
            """
        ).strip(),
        expected_output="A complete markdown research draft suitable for saving directly to a file.",
        agent=writer,
        context=[scout_task, analyst_task],
    )

