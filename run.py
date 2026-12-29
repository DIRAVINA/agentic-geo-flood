"""Run a flood assessment from a plain-language request.

    python run.py "Assess the flood in Alappuzha, Kerala in August 2018"
    python run.py "..." --planner rules        # without a language model
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from geoflood.agents.planner import DEFAULT_MODEL, PlanError  # noqa: E402
from geoflood.orchestrator import run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?", default="Assess the flood in Alappuzha, Kerala in August 2018")
    ap.add_argument("--planner", choices=["auto", "llm", "rules"], default="auto")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    ap.add_argument("--name", help="output folder name")
    a = ap.parse_args()
    try:
        state = run(a.query, planner=a.planner, model=a.model, name=a.name, verbose=True)
    except PlanError as e:
        print(f"Cannot plan this request: {e}")
        return 2
    print("\n" + Path(state["out_dir"], "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
