"""Hash-sealed local display-name mapping for face-gallery identities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "agu.face-display-roster.v1"


@dataclass(frozen=True)
class FaceDisplayRoster:
    source_manifest_sha256: str
    display_names: dict[str, str]
    roster_sha256: str

    def get(self, person_id: str) -> str | None:
        return self.display_names.get(str(person_id).strip())


def load_face_display_roster(path: str | Path) -> FaceDisplayRoster:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return parse_face_display_roster(payload)


def parse_face_display_roster(payload: Mapping[str, Any]) -> FaceDisplayRoster:
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported face display roster schema")
    if payload.get("benchmark_disjoint") is not True:
        raise ValueError("face display roster must be explicitly benchmark-disjoint")
    claimed_sha256 = str(payload.get("roster_sha256") or "").strip().lower()
    expected_sha256 = _canonical_sha256({**dict(payload), "roster_sha256": ""})
    if not claimed_sha256 or claimed_sha256 != expected_sha256:
        raise ValueError("face display roster hash mismatch")
    source_manifest_sha256 = str(payload.get("source_manifest_sha256") or "").strip().lower()
    if not _is_sha256(source_manifest_sha256):
        raise ValueError("face display roster source manifest hash is required")

    display_names: dict[str, str] = {}
    for raw in payload.get("persons") or []:
        person_id = str(raw.get("person_id") or "").strip()
        display_name = str(raw.get("display_name") or "").strip()
        if not person_id or person_id in display_names:
            raise ValueError("face display roster person IDs must be non-empty and unique")
        if not display_name:
            raise ValueError(f"face display name is required for {person_id}")
        display_names[person_id] = display_name
    if not display_names:
        raise ValueError("face display roster cannot be empty")
    return FaceDisplayRoster(
        source_manifest_sha256=source_manifest_sha256,
        display_names=display_names,
        roster_sha256=claimed_sha256,
    )


def seal_face_display_roster_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    sealed = {
        **dict(payload),
        "schema_version": SCHEMA_VERSION,
        "benchmark_disjoint": True,
        "roster_sha256": "",
    }
    sealed["roster_sha256"] = _canonical_sha256(sealed)
    return sealed


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: str) -> bool:
    if len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True
