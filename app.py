from __future__ import annotations

import argparse

from dotenv import load_dotenv

from research_agent.config import OUTPUT_FILE
from research_agent.crew import run_pipeline


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Autonomous Research & Drafting Pipeline using CrewAI"
    )
    parser.add_argument("research_topic", help="The research topic to investigate.")
    args = parser.parse_args()

    final_output = run_pipeline(args.research_topic)
    print(f"Saved draft to {OUTPUT_FILE}")
    print()
    print(final_output[:2000])


if __name__ == "__main__":
    main()
