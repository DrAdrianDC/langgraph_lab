"""Interactive CLI for the Agentic RAG Knowledge Assistant."""

from __future__ import annotations

import argparse
import sys

from src import __version__
from src.graph import get_graph
from src.schemas import FinalResponse


def run_query(query: str) -> FinalResponse:
    """Only expose the final state. Never echo API errors containing draft text."""
    try:
        return get_graph().invoke({"question": query})["final"]
    except Exception as exc:
        message = "Unable to complete this request. Check the corpus, API key and model provider."
        return FinalResponse(
            status="error", answer=f"{message} ({type(exc).__name__})",
        )


def print_response(response: FinalResponse) -> None:
    print(response.answer)
    if response.sources:
        print("\nSources:")
    for i, source in enumerate(response.sources, 1):
        label = source.title or source.source
        date = f"Document date: {source.date}" if source.date else ""
        details = " · ".join(filter(None, [label, date, source.warning]))
        print(f"[{i}] {details}")
        if source.url and source.url != label:
            print(f"    {source.url}")
        print(f"    {source.chunk_id} · «{source.quote}»")
    if response.notice:
        print(f"\n{response.notice}")


def run_interactive_loop() -> None:
    """Read questions from stdin until the user exits."""
    print(f"Agentic RAG Knowledge Assistant v{__version__}")
    print("Ask a question in English or type 'exit' to quit.\n")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        print_response(run_query(query))
        print()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Agentic RAG Knowledge Assistant (LangGraph)."
    )
    parser.add_argument("--version", action="version", version=f"v{__version__}")
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Ask a single question in English and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load environment variables and start the CLI."""
    args = parse_args(argv)
    try:
        get_graph()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.query:
        response = run_query(args.query)
        print_response(response)
        return int(response.status == "error")
    run_interactive_loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
