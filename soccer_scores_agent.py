"""Pydantic AI agent that answers questions about live soccer scores.

Uses the football-data.org API (free tier) as the live data source and
an OpenRouter-hosted model (via pydantic-ai's OpenRouter provider) as the
reasoning model.

Setup:
    uv sync
    # OPENROUTERAPIKEY lives in .env alongside this script (loaded automatically below)
    # add FOOTBALL_DATA_API_KEY=... to that same .env — https://www.football-data.org/client/register

    Pick any model slug from https://openrouter.ai/models by setting OPENROUTER_MODEL
    (defaults to anthropic/claude-sonnet-4.5).

Run:
    uv run soccer_scores_agent.py
    uv run soccer_scores_agent.py "How is Arsenal doing right now?"
    uv run soccer_scores_agent.py --demo "How is Arsenal doing right now?"
    # --demo swaps get_live_scores for a fake in-memory dataset, so the LLM's
    # tool-calling flow can be exercised without a FOOTBALL_DATA_API_KEY or
    # waiting for a real match to be live.
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

load_dotenv(Path(__file__).parent / ".env")

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-sonnet-4.5"


@dataclass
class Deps:
    client: httpx.AsyncClient
    api_key: str
    demo: bool = False


# Shaped like football-data.org's real /v4/matches response, just hardcoded —
# lets get_live_scores be tested without hitting the network or needing a key.
FAKE_LIVE_MATCHES = [
    {
        "competition": {"name": "Premier League", "code": "PL"},
        "homeTeam": {"shortName": "Arsenal", "name": "Arsenal FC"},
        "awayTeam": {"shortName": "Chelsea", "name": "Chelsea FC"},
        "score": {"fullTime": {"home": 2, "away": 1}},
        "minute": 67,
        "status": "IN_PLAY",
    },
    {
        "competition": {"name": "La Liga", "code": "PD"},
        "homeTeam": {"shortName": "Barcelona", "name": "FC Barcelona"},
        "awayTeam": {"shortName": "Real Madrid", "name": "Real Madrid CF"},
        "score": {"fullTime": {"home": 0, "away": 0}},
        "minute": 23,
        "status": "IN_PLAY",
    },
]


def _fake_matches(competition: str | None) -> list[dict]:
    if not competition:
        return FAKE_LIVE_MATCHES
    return [m for m in FAKE_LIVE_MATCHES if m["competition"]["code"] == competition.upper()]


def _build_model() -> OpenRouterModel:
    openrouter_key = os.environ.get("OPENROUTERAPIKEY")
    if not openrouter_key:
        raise SystemExit(
            "Set OPENROUTERAPIKEY (in .env) — get one at https://openrouter.ai/keys"
        )
    return OpenRouterModel(
        os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
        provider=OpenRouterProvider(api_key=openrouter_key),
    )


agent = Agent(
    _build_model(),
    deps_type=Deps,
    system_prompt=(
        "You are a soccer scores assistant. Always call the `get_live_scores` tool "
        "before answering a question about matches, scores, or standings-in-progress. "
        "Summarize results clearly: competition, both teams, current score, and match "
        "minute or status. If nothing is live, say so plainly rather than guessing."
    ),
)


@agent.tool
async def get_live_scores(ctx: RunContext[Deps], competition: str | None = None) -> str:
    """Fetch currently live soccer matches, optionally filtered to one competition.

    Args:
        competition: Optional competition code to narrow the search, e.g. "PL"
            (Premier League), "CL" (Champions League), "PD" (La Liga), "BL1"
            (Bundesliga), "SA" (Serie A), "FL1" (Ligue 1). Omit to fetch all
            live matches worldwide.
    """
    if ctx.deps.demo:
        matches = _fake_matches(competition)
    else:
        params: dict[str, str] = {"status": "LIVE"}
        if competition:
            params["competitions"] = competition

        response = await ctx.deps.client.get(
            f"{FOOTBALL_DATA_BASE_URL}/matches",
            params=params,
            headers={"X-Auth-Token": ctx.deps.api_key},
        )
        response.raise_for_status()
        matches = response.json().get("matches", [])

    if not matches:
        return "No matches are currently live."

    lines = []
    for m in matches:
        home = m["homeTeam"]["shortName"] or m["homeTeam"]["name"]
        away = m["awayTeam"]["shortName"] or m["awayTeam"]["name"]
        score = m["score"]["fullTime"]
        home_score = score["home"] if score["home"] is not None else 0
        away_score = score["away"] if score["away"] is not None else 0
        clock = f"{m['minute']}'" if m.get("minute") else m["status"]
        lines.append(f"[{m['competition']['name']}] {home} {home_score}-{away_score} {away} ({clock})")

    return "\n".join(lines)


async def run(question: str, demo: bool = False) -> str:
    football_data_key = os.environ.get("FOOTBALL_DATA_API_KEY")
    if not demo and not football_data_key:
        raise SystemExit(
            "Set FOOTBALL_DATA_API_KEY — get a free key at "
            "https://www.football-data.org/client/register"
        )

    async with httpx.AsyncClient(timeout=10) as client:
        deps = Deps(client=client, api_key=football_data_key or "", demo=demo)
        result = await agent.run(question, deps=deps)
        return result.output


def main() -> None:
    args = sys.argv[1:]
    demo = "--demo" in args
    args = [a for a in args if a != "--demo"]
    question = " ".join(args) or "What soccer matches are live right now?"
    print(asyncio.run(run(question, demo=demo)))


if __name__ == "__main__":
    main()
