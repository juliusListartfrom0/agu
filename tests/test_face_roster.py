from __future__ import annotations

import pytest

from app.analysis.face_roster import (
    parse_face_display_roster,
    seal_face_display_roster_payload,
)


def test_face_display_roster_is_hash_sealed_and_lookup_is_local() -> None:
    payload = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": "a" * 64,
            "runtime_consumable": True,
            "persons": [{"person_id": "player-001", "display_name": "Alice"}],
        }
    )

    roster = parse_face_display_roster(payload)

    assert roster.get("player-001") == "Alice"
    assert roster.get("missing") is None


def test_face_display_roster_rejects_tampering_and_missing_names() -> None:
    payload = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": "a" * 64,
            "persons": [{"person_id": "player-001", "display_name": "Alice"}],
        }
    )
    payload["persons"][0]["display_name"] = "Tampered"
    with pytest.raises(ValueError, match="hash mismatch"):
        parse_face_display_roster(payload)

    invalid = seal_face_display_roster_payload(
        {
            "source_manifest_sha256": "a" * 64,
            "persons": [{"person_id": "player-001", "display_name": ""}],
        }
    )
    with pytest.raises(ValueError, match="display name is required"):
        parse_face_display_roster(invalid)
