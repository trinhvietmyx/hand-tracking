"""Append-only JSONL logging for camera evaluation; never records image content."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic_ns


class RuntimeEventLog:
    """Write one privacy-preserving evaluation session without overwriting logs."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path, metadata: dict):
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._started_ns = monotonic_ns()
        self._closed = False
        self._file = self.path.open("x", encoding="utf-8", newline="\n")
        try:
            self.write(
                "session_started",
                schema_version=self.SCHEMA_VERSION,
                wall_time_utc=datetime.now(timezone.utc).isoformat(),
                monotonic_start_ms=self._started_ns / 1_000_000,
                metadata=metadata,
            )
        except Exception:
            self._file.close()
            self._closed = True
            self.path.unlink(missing_ok=True)
            raise

    def write(self, event: str, **fields) -> None:
        if self._closed:
            raise ValueError("evaluation log is closed")
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event must be a non-empty string")
        record = {"event": event, **fields}
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._file.write(encoded + "\n")
        self._file.flush()

    def close(self, summary: dict | None = None, status: str = "completed", error_type: str | None = None) -> None:
        if self._closed:
            return
        if status not in ("completed", "failed", "interrupted"):
            raise ValueError("status must be completed, failed, or interrupted")
        fields = {
            "status": status,
            "wall_time_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_elapsed_ms": (monotonic_ns() - self._started_ns) / 1_000_000,
        }
        if summary is not None:
            fields["summary"] = summary
        if error_type is not None:
            fields["error_type"] = error_type
        try:
            self.write("session_ended", **fields)
        finally:
            self._file.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            self.close(status="failed", error_type=exc_type.__name__)
        return False
