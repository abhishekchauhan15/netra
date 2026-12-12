"""What the user asked Netra to keep: things ("this is my morning BP tablet"), notes, contacts and events.

One JSON file. `kind` is thing | note | contact | event | place; items saved before 2026-12-11 have no kind and are things.
Their search vectors live in a local database next to it (note_index.py)."""

from __future__ import annotations  # MemoryStore.list would shadow list[...] in annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .note_index import NoteIndex

log = logging.getLogger("netra.memory")


class MemoryStore:
    def __init__(self, path: Path):
        self.path = path
        self.index = NoteIndex(path.with_name("notes.lancedb"))
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text("utf-8"))
        except json.JSONDecodeError as e:
            # Don't silently wipe someone's saved medicines: keep the bad file and start fresh beside it.
            backup = self.path.with_suffix(".corrupt.json")
            self.path.rename(backup)
            log.error("Memory file %s was corrupt; moved to %s", self.path, backup, exc_info=e)
            return []

    def _save(self, items: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.path)

    def list(self, include_thumbs: bool = False) -> list[dict]:
        with self._lock:
            items = self._load()
        if include_thumbs:
            return items
        return [{k: v for k, v in i.items() if k != "thumb"} for i in items]

    def add(self, label: str, description: str, thumb_b64: str | None, kind: str = "thing", **extra) -> dict:
        """extra: phone (contact), starts_at (event), lat + lon (place). Saving a contact or place again under the same name replaces it."""
        item = {
            "id": uuid.uuid4().hex[:8],
            "kind": kind,
            "label": label.strip(),
            "description": description.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "thumb": thumb_b64,
            **extra,
        }
        with self._lock:
            items = self._load()
            if kind in ("contact", "place"):
                old = next((i for i in items if i.get("kind") == kind and i["label"].casefold() == item["label"].casefold()), {})
                if old.get("emergency"):
                    item["emergency"] = True   # a corrected number is still the emergency contact
                items = [i for i in items if i.get("kind") != kind or i["label"].casefold() != item["label"].casefold()]
            items.append(item)
            self._save(items)
        return item

    def mark_emergency(self, item_id: str) -> None:
        """Make this contact the one called in an emergency (only one at a time)."""
        with self._lock:
            items = self._load()
            for i in items:
                if i.get("kind") == "contact":
                    i["emergency"] = i["id"] == item_id
            self._save(items)

    def delete(self, item_id: str) -> bool:
        with self._lock:
            items = self._load()
            kept = [i for i in items if i["id"] != item_id]
            if len(kept) == len(items):
                return False
            self._save(kept)
        return True
