"""Live baseball scores from ESPN's public scoreboard endpoint — no API key needed.

ESPN's site API (site.api.espn.com) is unauthenticated and free to call.
No signup, no .env, and no LLM required.

Run:
    uv run espn_live_scores.py
    uv run espn_live_scores.py --league NCAA
    uv run espn_live_scores.py --demo   # fake data, skips the network call
"""

from __future__ import annotations

import argparse
import asyncio

import httpx

ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/baseball"

LEAGUES = {
    "MLB": "mlb",
    "NCAA": "college-baseball",
}


def _resolve_slug(league: str) -> str:
    return LEAGUES.get(league.upper(), league)


def _parse_scoreboard(data: dict, slug: str) -> list[str]:
    lines = []
    for event in data.get("events", []):
        competition = event["competitions"][0]
        status = competition["status"]["type"]
        if status["state"] != "in":  # only live games
            continue

        competitors = {c["homeAway"]: c for c in competition["competitors"]}
        home, away = competitors["home"], competitors["away"]
        league_name = data.get("leagues", [{}])[0].get("name", slug)
        lines.append(
            f"[{league_name}] {home['team']['shortDisplayName']} {home['score']}-"
            f"{away['score']} {away['team']['shortDisplayName']} ({status['shortDetail']})"
        )
    return lines


async def _fetch_scoreboard(client: httpx.AsyncClient, slug: str) -> list[str]:
    response = await client.get(f"{ESPN_BASE_URL}/{slug}/scoreboard")
    response.raise_for_status()
    return _parse_scoreboard(response.json(), slug)


# Shaped like a real ESPN scoreboard response, just with a game marked "in
# progress" — lets you check the tool end-to-end without waiting for a real
# live game to happen to be on.
DEMO_SCOREBOARD = {
    "leagues": [{"name": "Major League Baseball (demo)"}],
    "events": [
        {
            "competitions": [
                {
                    "status": {
                        "type": {
                            "state": "in",
                            "shortDetail": "Top 7th",
                        }
                    },
                    "competitors": [
                        {
                            "homeAway": "home",
                            "team": {"shortDisplayName": "Dodgers"},
                            "score": "4",
                        },
                        {
                            "homeAway": "away",
                            "team": {"shortDisplayName": "Giants"},
                            "score": "2",
                        },
                    ],
                }
            ]
        }
    ],
}


async def get_live_scores(league: str | None = None, demo: bool = False) -> str:
    if demo:
        return "\n".join(_parse_scoreboard(DEMO_SCOREBOARD, "demo"))

    slugs = [_resolve_slug(league)] if league else list(LEAGUES.values())

    async with httpx.AsyncClient(timeout=10) as client:
        results = await asyncio.gather(
            *(_fetch_scoreboard(client, slug) for slug in slugs),
            return_exceptions=True,
        )

    lines = []
    for slug, result in zip(slugs, results):
        if isinstance(result, Exception):
            continue
        lines.extend(result)

    return "\n".join(lines) if lines else "No games are currently live."


def main() -> None:
    parser = argparse.ArgumentParser(description="Show live baseball scores (no API key required).")
    parser.add_argument(
        "--league",
        help="Limit to one league, e.g. MLB, NCAA, or any ESPN slug like mlb.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Return a fake in-progress game instead of calling ESPN, for testing.",
    )
    args = parser.parse_args()
    print(asyncio.run(get_live_scores(args.league, demo=args.demo)))


if __name__ == "__main__":
    main()
