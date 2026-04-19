from __future__ import annotations

from crewai import Crew, Process

from research_agent.agents import create_analyst, create_scout, create_writer
from research_agent.config import OUTPUT_FILE
from research_agent.llm import build_llm
from research_agent.output import extract_output_text
from research_agent.tasks import create_analyst_task, create_scout_task, create_writer_task


def run_pipeline(research_topic: str) -> str:
    llm = build_llm()

    scout = create_scout(llm)
    analyst = create_analyst(llm)
    writer = create_writer(llm)

    scout_task = create_scout_task(research_topic, scout)
    analyst_task = create_analyst_task(analyst, scout_task)
    writer_task = create_writer_task(research_topic, writer, scout_task, analyst_task)

    crew = Crew(
        agents=[scout, analyst, writer],
        tasks=[scout_task, analyst_task, writer_task],
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff()
    output_text = extract_output_text(result)
    OUTPUT_FILE.write_text(output_text, encoding="utf-8")
    return output_text

