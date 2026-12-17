from __future__ import annotations

from typing import Any

import httpx

from packages.core.config import Settings


async def enrich_entity_external(
    name: str,
    settings: Settings,
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Optionally enrich a named entity using TMDB, OMDB, or Brave Search when keys exist."""
    results: dict[str, Any] = {"query": name, "sources": []}
    if not name.strip():
        return results

    async def _run(http: httpx.AsyncClient) -> None:
        if settings.tmdb_api_key:
            r = await http.get(
                "https://api.themoviedb.org/3/search/person",
                params={"api_key": settings.tmdb_api_key, "query": name},
            )
            if r.status_code == 200:
                hits = (r.json().get("results") or [])[:3]
                if hits:
                    results["tmdb"] = [
                        {
                            "name": h.get("name"),
                            "known_for_department": h.get("known_for_department"),
                            "popularity": h.get("popularity"),
                        }
                        for h in hits
                    ]
                    results["sources"].append("tmdb")

        if settings.omdb_api_key:
            r = await http.get(
                "https://www.omdbapi.com/",
                params={"apikey": settings.omdb_api_key, "t": name},
            )
            if r.status_code == 200 and r.json().get("Response") == "True":
                data = r.json()
                results["omdb"] = {
                    "title": data.get("Title"),
                    "year": data.get("Year"),
                    "actors": data.get("Actors"),
                    "plot": data.get("Plot"),
                }
                results["sources"].append("omdb")

        if settings.brave_api_key:
            r = await http.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": name, "count": 3},
                headers={"X-Subscription-Token": settings.brave_api_key},
            )
            if r.status_code == 200:
                web_hits = ((r.json().get("web") or {}).get("results") or [])[:3]
                if web_hits:
                    results["brave"] = [
                        {
                            "title": w.get("title"),
                            "url": w.get("url"),
                            "description": w.get("description"),
                        }
                        for w in web_hits
                    ]
                    results["sources"].append("brave")

    if client is not None:
        await _run(client)
    else:
        async with httpx.AsyncClient(timeout=8.0) as http:
            await _run(http)

    return results
