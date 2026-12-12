"""Live information for questions the camera and the notes can't answer: weather and web search. Both free, no key.

- weather: Open-Meteo, for a named place or the phone's location (rounded to about 1 km before it is sent).
- search: Tavily when TAVILY_API_KEY is set. Without a key, or if it fails: Brave web + Bing news results through the `ddgs` package (unofficial, so it can stop working).
Both return plain facts as text; the model turns them into one spoken sentence.
"""

import asyncio
import logging
import re
from urllib.parse import urljoin

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException

from .config import settings
from .vision import VisionError

log = logging.getLogger("netra.lookup")
GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
TAVILY = "https://api.tavily.com/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
SEARCH_TIMEOUT_S = 6
# Tested from India on 2026-12-11: these answer; DuckDuckGo, Mojeek and Startpage returned nothing. Yahoo is the spare.
ENGINES = {"text": "brave,yahoo", "news": "bing,yahoo"}
BRAVE = "https://search.brave.com"   # Brave's links come as "/go/..." redirects on its own site
# Snippets rarely hold the answer itself (a price, a score), so the first pages are read as well.
PAGES, PAGE_CHARS, PAGE_TIMEOUT_S = 3, 2500, 5

# WMO weather codes -> words (https://open-meteo.com/en/docs)
SKY = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
       51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
       71: "light snow", 73: "snow", 75: "heavy snow", 80: "light showers", 81: "showers", 82: "violent showers",
       95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


async def _get(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    try:
        r = await client.get(url, params=params)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        log.warning("Open-Meteo failed: %s %s", url, params, exc_info=e)
        raise VisionError("I couldn't get the weather: the weather service isn't answering. Try again in a minute.", 503) from e


async def weather(place: str, lat: float | None, lon: float | None) -> str:
    """Current weather and a 3-day forecast. `place` wins over the phone's location."""
    async with httpx.AsyncClient(timeout=8) as client:
        name = "the user's current location"
        if place:
            found = (await _get(client, GEOCODE, {"name": place, "count": 10})).get("results") or []
            if not found:
                return f'No place called "{place}" was found. Ask them for a nearby bigger town.'
            # Villages share names with cities ("Hubli" lists a village first): take the one with the most people.
            best = max(found, key=lambda p: p.get("population") or 0)
            lat, lon = best["latitude"], best["longitude"]
            name = ", ".join(x for x in (best["name"], best.get("admin1"), best.get("country")) if x)
        data = await _get(client, FORECAST, {
            "latitude": round(lat, 2), "longitude": round(lon, 2), "timezone": "auto", "forecast_days": 3,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"})
    try:
        c, d = data["current"], data["daily"]
        lines = [f"Weather for {name}. Now: {c['temperature_2m']}°C, feels like {c['apparent_temperature']}°C, "
                 f"{SKY.get(c['weather_code'], 'unknown sky')}, humidity {c['relative_humidity_2m']}%, "
                 f"rain {c['precipitation']} mm, wind {c['wind_speed_10m']} km/h."]
        for i, day in enumerate(d["time"]):
            lines.append(f"{day}: {d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]}°C, "
                         f"{SKY.get(d['weather_code'][i], 'unknown sky')}, rain chance {d['precipitation_probability_max'][i]}%.")
    except (KeyError, IndexError, TypeError) as e:
        log.error("Unexpected Open-Meteo answer: %r", str(data)[:500], exc_info=e)
        raise VisionError("I couldn't read the weather service's answer. Try again in a minute.", 502) from e
    return "\n".join(lines)


# Questions whose answer changes daily: search news, where every result carries a date.
FRESH = re.compile(r"\b(today|latest|last|current|now|news|score|won|result|price|rate)\b", re.IGNORECASE)


async def web_search(query: str) -> str:
    if settings.tavily_api_key:
        try:
            return await _tavily(query)
        except (httpx.HTTPError, ValueError, KeyError) as e:
            # status only: the request carries the key
            log.warning("Tavily failed for %r (%s); using the keyless search", query, getattr(getattr(e, "response", None), "status_code", type(e).__name__))
    return await _keyless_search(query)


async def _tavily(query: str) -> str:
    async def one(client: httpx.AsyncClient, topic: str) -> dict:
        r = await client.post(TAVILY, headers={"Authorization": f"Bearer {settings.tavily_api_key}"}, json={
            "query": query, "topic": topic, "max_results": 5, "include_answer": topic == "general"})
        r.raise_for_status()
        return r.json()

    async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_S) as client:
        bodies = await asyncio.gather(*(one(client, t) for t in (["general", "news"] if FRESH.search(query) else ["general"])))
    lines = [f"- [summary, undated] {b['answer']}" for b in bodies if b.get("answer")]
    for b in bodies:
        lines += [f"- [web{', ' + r['published_date'] if r.get('published_date') else ''}] {r['title']}: {r['content'][:900]}" for r in b["results"]]
    if not lines:
        raise ValueError("no results")
    return "\n".join(lines)


async def _keyless_search(query: str) -> str:
    """Top web and news results as text, with the start of the first pages. One of the two failing is fine; nothing at all is an error they hear."""
    def run(kind: str) -> list[dict]:
        return getattr(DDGS(timeout=SEARCH_TIMEOUT_S), kind)(query, region="in-en", backend=ENGINES[kind], max_results=5 if kind == "text" else 4)

    results = await asyncio.gather(*(asyncio.to_thread(run, k) for k in ("text", "news")), return_exceptions=True)
    lines = []
    for kind, res in zip(("web", "news"), results, strict=True):
        if isinstance(res, DDGSException):
            log.warning("%s search for %r: %s", kind, query, res)
        elif isinstance(res, BaseException):
            raise res
        else:
            lines += [f"- [{kind}{', ' + r['date'][:10] if r.get('date') else ''}] {r.get('title', '')}: {r.get('body', '')[:400]}" for r in res]
    if not lines:
        # the package reports a blocked search and an empty one the same way, so say only what is certain
        raise VisionError("I couldn't find anything on the web for that just now. Ask it another way, or try again in a minute.", 502)
    if not isinstance(results[0], BaseException):
        lines += await _read_pages([urljoin(BRAVE, r["href"]) for r in results[0] if r.get("href")][:PAGES])
    return "\n".join(lines)


async def _read_pages(urls: list[str]) -> list[str]:
    """Plain text of each page. A page that is slow, blocked or broken is skipped: the snippets are still there."""
    async def read(url: str) -> str:
        try:
            page = await asyncio.wait_for(
                asyncio.to_thread(lambda: DDGS(timeout=PAGE_TIMEOUT_S).extract(url, fmt="text_plain")), PAGE_TIMEOUT_S + 1)
        except (DDGSException, TimeoutError) as e:
            log.info("couldn't read %s: %s", url, e or type(e).__name__)
            return ""
        text = " ".join(str(page.get("content") or "").split())
        return f"- [page {url}] {text[:PAGE_CHARS]}" if text else ""
    return [t for t in await asyncio.gather(*map(read, urls)) if t]
