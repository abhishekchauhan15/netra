"""Local vector database (LanceDB, a folder on this computer) for finding notes by meaning.

It holds only ids and vectors. The notes themselves stay in memory.json, so this can always be deleted and rebuilt.
"""

import logging
from pathlib import Path

import lancedb

log = logging.getLogger("netra.memory")
TABLE = "notes"


class NoteIndex:
    def __init__(self, path: Path):
        self.path = path
        self._table = None

    def _open(self):
        if self._table is None:
            db = lancedb.connect(str(self.path))
            if TABLE in db.list_tables().tables:
                self._table = db.open_table(TABLE)
        return self._table

    def ids(self) -> set[str]:
        table = self._open()
        return set() if table is None else {r["id"] for r in table.search().select(["id"]).limit(table.count_rows() or 1).to_list()}

    def add(self, vectors: dict[str, list[float]]) -> None:
        if not vectors:
            return
        rows = [{"id": i, "vector": v} for i, v in vectors.items()]
        table = self._open()
        if table is None:
            self._table = lancedb.connect(str(self.path)).create_table(TABLE, data=rows)
        else:
            table.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(rows)

    def remove(self, ids: set[str]) -> None:
        table = self._open()
        if table is not None and ids:
            table.delete("id IN (" + ", ".join("'" + i.replace("'", "''") + "'" for i in sorted(ids)) + ")")

    def search(self, vector: list[float], top: int) -> list[str]:
        """Ids of the closest notes, best first."""
        table = self._open()
        if table is None:
            return []
        return [r["id"] for r in table.search(vector).distance_type("cosine").select(["id", "_distance"]).limit(top).to_list()]
