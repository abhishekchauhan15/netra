"""Finding places and walking routes with free OpenStreetMap services (no key, fair-use limits).

- Nominatim: place search, what's nearby, "where am I". At most 1 request a second, which is enforced here.
- Photon: a second place search for spellings Nominatim doesn't know.
- routing.openstreetmap.de: walking routes (OSRM).
These need the phone's exact position, so it is sent to them; it is never logged here.
"""

import asyncio
import logging
import math
import re
import time
from difflib import SequenceMatcher

import httpx

from .vision import VisionError

log = logging.getLogger("netra.places")
NOMINATIM = "https://nominatim.openstreetmap.org"
PHOTON = "https://photon.komoot.io/api/"
ROUTER = "https://routing.openstreetmap.de/routed-foot/route/v1/foot"
HEADERS = {"User-Agent": "netra-prototype/0.1"}   # generic on purpose: no personal details to outside services
MAX_WALK_KM = 12
NEARBY_KM = 2

# what people say -> OpenStreetMap tag
CATEGORIES = {
    "pharmacy": "amenity=pharmacy", "hospital": "amenity=hospital", "clinic": "amenity=clinic", "atm": "amenity=atm",
    "bank": "amenity=bank", "toilet": "amenity=toilets", "bus_stop": "highway=bus_stop", "bus_station": "amenity=bus_station",
    "railway_station": "railway=station", "restaurant": "amenity=restaurant", "cafe": "amenity=cafe", "police": "amenity=police",
    "petrol_pump": "amenity=fuel", "temple": "amenity=place_of_worship", "supermarket": "shop=supermarket",
    "grocery": "shop=convenience", "post_office": "amenity=post_office", "park": "leisure=park", "hotel": "tourism=hotel",
}

ALSO_CALLED = {"medical shop": "pharmacy", "medical store": "pharmacy", "medical": "pharmacy", "chemist": "pharmacy", "cash machine": "atm",
               "washroom": "toilet", "restroom": "toilet", "public toilet": "toilet", "petrol bunk": "petrol_pump",
               "metro station": "railway_station", "train station": "railway_station", "police station": "police"}
UNNAMED = {"atm": "ATM", "toilet": "public toilet", "pharmacy": "medical shop"}

_lock = asyncio.Lock()
_last = 0.0


async def _nominatim(path: str, params: dict) -> object:
    global _last
    async with _lock:
        await asyncio.sleep(max(0.0, 1.05 - (time.monotonic() - _last)))
        _last = time.monotonic()
        return await _get(NOMINATIM + path, {**params, "format": "jsonv2", "accept-language": "en"}, "map search")


async def _get(url: str, params: dict, what: str) -> object:
    try:
        async with httpx.AsyncClient(timeout=6, headers=HEADERS) as c:
            r = await c.get(url, params=params)
            r.raise_for_status()
            return r.json()
    except (httpx.HTTPError, ValueError) as e:
        # the URL and parameters hold the user's position: log only the kind of failure
        log.warning("%s failed: %s %s", what, type(e).__name__, getattr(getattr(e, "response", None), "status_code", ""))
        raise VisionError(f"The {what} service isn't answering. Try again in a minute.", 503) from None


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12_742_000 * math.asin(math.sqrt(a))


def _box(lat: float, lon: float, km: float) -> str:
    dy, dx = km / 111, km / (111 * math.cos(math.radians(lat)))
    return f"{lon - dx:.5f},{lat + dy:.5f},{lon + dx:.5f},{lat - dy:.5f}"


def _nearest(found: list[dict], lat: float, lon: float, unnamed: str = "") -> dict | None:
    if not found:
        return None
    best = min(found, key=lambda p: distance_m(lat, lon, float(p["lat"]), float(p["lon"])))
    parts = [x.strip() for x in (best.get("display_name") or "").split(",")]
    name = best.get("name") or unnamed or parts[0]   # an ATM without a name would be read as its house number
    area = next((x for x in parts[1:] if x != name and not x.isdigit()), "")
    return {"name": name, "area": area, "lat": float(best["lat"]), "lon": float(best["lon"])}


def category_of(title: str) -> str | None:
    """"nearest ATM" -> "atm"; None when it's the name of one particular place."""
    t = re.sub(r"^(the |a |an )?(nearest|closest|nearby) |^(the|a|an) | near ?(me|by)$", "", title.casefold().replace("_", " ").strip())
    t = ALSO_CALLED.get(t, t).replace(" ", "_")
    return t if t in CATEGORIES else None


def _words(text: str) -> set[str]:
    same = {"defense": "defence", "center": "centre", "theater": "theatre", "hubli": "hubballi", "bangalore": "bengaluru", "mysore": "mysuru"}
    return {same.get(w, w) for w in re.findall(r"\w+", text.casefold()) if len(w) > 2}


def _best_named(found: list[dict], query: str) -> list[dict]:
    """Keep only the places whose own name fits the query best. The map also matches on address, so a restaurant at
    "Indiranagar Metro Station" comes back for that station, and the restaurant may be nearer."""
    score = lambda p: len(_words(query) & _words(p.get("name") or ""))
    best = max(map(score, found), default=0)
    return [p for p in found if score(p) == best] if best else []


async def _photon(query: str, lat: float, lon: float) -> dict | None:
    """Photon guesses at spellings, so take only places within reach whose name shares a word with what was asked."""
    data = await _get(PHOTON, {"q": query, "lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "limit": 10, "lang": "en"}, "map search")
    near = []
    for f in data.get("features") or []:
        (x, y), p = f["geometry"]["coordinates"], f["properties"]
        name = p.get("name") or ""
        if distance_m(lat, lon, y, x) <= MAX_WALK_KM * 1000:
            near.append({"name": name, "display_name": ", ".join([name, p.get("street") or p.get("district") or p.get("city") or ""]), "lat": y, "lon": x})
    return _nearest(_best_named(near, query), lat, lon)


async def find(query: str, lat: float, lon: float, anywhere: bool = True) -> dict | None:
    """The closest place with this name: first within reach on foot, then (if `anywhere`) in the whole world."""
    query = re.sub(r"^the ", "", query.strip(), flags=re.IGNORECASE)   # "The Leela Palace" isn't found, "Leela Palace" is
    try:
        near = await _nominatim("/search", {"q": query, "limit": 10, "viewbox": _box(lat, lon, MAX_WALK_KM), "bounded": 1})
    except VisionError as e:
        log.warning("first place search is down, using the second: %s", e.message)
        near, anywhere = [], False
    found = _nearest(_best_named(near, query), lat, lon) or await _photon(query, lat, lon)
    if found or not anywhere:
        return found
    return (_nearest(_best_named(await _nominatim("/search", {"q": query, "limit": 5}), query), lat, lon))


async def nearby(category: str, lat: float, lon: float) -> dict | None:
    tag = CATEGORIES.get(category)
    q = f"[{tag}]" if tag else category.replace("_", " ")
    return _nearest(await _nominatim("/search", {"q": q, "limit": 20, "viewbox": _box(lat, lon, NEARBY_KM), "bounded": 1}), lat, lon,
                    UNNAMED.get(category) or category.replace("_", " "))


# ---------------------------------------------------------------- local names, so a spoken place name is heard right
# Indian cities go by two names, and people say either.
OTHER_NAME = {"Hubli": "Hubballi", "Hubballi": "Hubli", "Bengaluru": "Bangalore", "Mysuru": "Mysore", "Belagavi": "Belgaum", "Mangaluru": "Mangalore",
              "Shivamogga": "Shimoga", "Kalaburagi": "Gulbarga", "Vijayapura": "Bijapur", "Mumbai": "Bombay", "Chennai": "Madras", "Pune": "Poona",
              "Kolkata": "Calcutta", "Gurugram": "Gurgaon", "Dharwad": "Dharwar", "Ballari": "Bellary", "Tumakuru": "Tumkur"}
LOCAL_TAGS = ("place=suburb", "place=neighbourhood", "railway=station", "amenity=bus_station", "tourism=attraction", "amenity=hospital")
_areas: dict[str, dict] = {}     # about 10 km squares -> {"city": …, "names": […]}


def area_key(lat: float, lon: float) -> str:
    return f"{lat:.1f},{lon:.1f}"


def area(key: str | None) -> dict:
    return _areas.get(key or "", {"city": "", "names": []})


async def learn_area(lat: float, lon: float) -> None:
    """Collect the names of areas, stations and landmarks around here (about 7 s, in the background, once per area)."""
    key = area_key(lat, lon)
    if key in _areas:
        return
    _areas[key] = {"city": "", "names": []}   # claims it, so two questions don't both fetch it
    try:
        a = (await _nominatim("/reverse", {"lat": f"{lat:.2f}", "lon": f"{lon:.2f}", "zoom": 14, "addressdetails": 1})).get("address") or {}
        city = next((a[k] for k in ("city", "town", "municipality", "county") if a.get(k)), "")
        names = [n for n in (city, OTHER_NAME.get(city)) if n]
        _areas[key] = {"city": " / ".join(names), "names": names}
        for tag in LOCAL_TAGS:
            found = await _nominatim("/search", {"q": f"[{tag}]", "limit": 40, "viewbox": _box(lat, lon, 8), "bounded": 1})
            names += [p["name"].strip() for p in found if 3 < len(p.get("name") or "") <= 40 and p["name"].isascii()]
            _areas[key]["names"] = names = list(dict.fromkeys(names))
        log.info("learned %d local names around %s", len(names), city or "an unnamed area")
    except VisionError as e:
        # Names are only a help for hearing: keep what was found, and let the next question try again if that's nothing.
        log.warning("couldn't load the local place names: %s", e.message)
        if not _areas[key]["names"]:
            del _areas[key]


def sounds_heard(name: str, transcript: str) -> bool:
    """Does the transcript contain something close to this name? False means the name was worked out some other way, so ask
    before trusting it. Only Latin script can be compared with the (Latin) map name; anything else counts as heard."""
    said = re.findall(r"\w+", transcript.casefold())
    want = [w for w in re.findall(r"\w+", name.casefold()) if w != "the"]
    if not want or not said or not "".join(said).isascii():
        return True
    target = "".join(want)
    chunks = ["".join(said[i:i + n]) for n in range(1, len(want) + 2) for i in range(len(said) - n + 1)]
    return max((SequenceMatcher(None, target, c).ratio() for c in chunks), default=0) >= 0.75


def is_the_one(query: str, place: dict) -> bool:
    """The place carries every word they asked for, so it was heard right."""
    return _words(re.sub(r"^the ", "", query, flags=re.IGNORECASE)) <= _words(place["name"] + " " + place["area"])


async def where(lat: float, lon: float) -> str:
    """Facts about this spot, for the model to say."""
    here = await _nominatim("/reverse", {"lat": f"{lat:.5f}", "lon": f"{lon:.5f}", "zoom": 18, "addressdetails": 1})
    a = here.get("address") or {}
    area = next((a[k] for k in ("neighbourhood", "suburb", "quarter", "village", "city_district") if a.get(k)), "")
    city = next((a[k] for k in ("city", "town", "municipality", "county") if a.get(k)), "")
    if not (here.get("name") or a.get("road") or area or city):
        return "The map has nothing recorded at this spot."
    return (f"Map position (can be off by 10 metres): near {here.get('name') or 'no named building'}, "
            f"road: {a.get('road') or 'unnamed'}, area: {area or 'unknown'}, city: {city or 'unknown'}.")


async def route(lat: float, lon: float, to_lat: float, to_lon: float) -> dict:
    """Walking route: {distance_m, minutes, line: [[lat, lon]…], steps: [{type, modifier, name, distance}]}."""
    data = await _get(f"{ROUTER}/{lon:.6f},{lat:.6f};{to_lon:.6f},{to_lat:.6f}",
                      {"steps": "true", "overview": "full", "geometries": "geojson"}, "walking directions")
    if data.get("code") != "Ok" or not data.get("routes"):
        raise VisionError("I couldn't find a walking route there.", 404)
    r = data["routes"][0]
    return {
        "distance_m": round(r["distance"]), "minutes": max(1, round(r["duration"] / 60)),
        "line": [[c[1], c[0]] for c in r["geometry"]["coordinates"]],
        "steps": [{"type": s["maneuver"]["type"], "modifier": s["maneuver"].get("modifier", ""), "name": s.get("name", ""),
                   "distance": s["distance"]} for leg in r["legs"] for s in leg["steps"]],
    }
