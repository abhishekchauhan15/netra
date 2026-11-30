"""The user's saved things ("this is my morning BP tablet"), kept in a JSON file."""

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("netra.memory")


class MemoryStore:
    def __init__(self, path: Path):
        self.path = path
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

    def add(self, label: str, description: str, thumb_b64: str | None) -> dict:
        item = {
            "id": uuid.uuid4().hex[:8],
            "label": label.strip(),
            "description": description.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "thumb": thumb_b64,
        }
        with self._lock:
            items = self._load()
            items.append(item)
            self._save(items)
        return item

    def delete(self, item_id: str) -> bool:
        with self._lock:
            items = self._load()
            kept = [i for i in items if i["id"] != item_id]
            if len(kept) == len(items):
                return False
            self._save(kept)
        return True
