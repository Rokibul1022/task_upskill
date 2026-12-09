"""Terminal entry point for testing the agent without the web UI.

Usage:
    python cli.py "Remind me to review the PR at 4 PM and list my current tasks"
"""
import json
import sys

from app.agent import run_agent


def main() -> None:
    message = " ".join(sys.argv[1:])
    result = run_agent(message)
    print("Final answer:\n" + result["final_answer"])
    print("\nFull result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
