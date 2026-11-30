"""CSV telemetry logging for offline analysis of a drive."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import IO


class TelemetryLogger:
    def __init__(self, directory: str | Path, prefix: str = "drive") -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"{prefix}_{stamp}.csv"
        self._file: IO[str] = self.path.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None

    def log(self, row: dict[str, object]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._file, fieldnames=list(row))
            self._writer.writeheader()
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> TelemetryLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_csv(rows: list[dict[str, object]], path: str | Path) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
