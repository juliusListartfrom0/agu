#!/usr/bin/env python3
"""Seal exhaustive human decisions for an anonymous face-gallery review queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis.face_roster import FaceDisplayRoster, load_face_display_roster  # noqa: E402

DECISION_SCHEMA = "agu.face-gallery-candidate-decisions.v1"
ALLOWED_DECISIONS = {"confirmed", "rejected", "unresolved"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-review", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def seal_candidate_decisions(
    candidate_review: Mapping[str, Any],
    decision_payload: Mapping[str, Any],
    roster: FaceDisplayRoster,
) -> dict[str, Any]:
    review_sha = _validated_review_sha(candidate_review)
    if candidate_review.get("review_only") is not True:
        raise ValueError("candidate review must be review-only")
    if candidate_review.get("identity_verified") is not False:
        raise ValueError("candidate review must remain identity-unverified")
    if decision_payload.get("schema_version") != DECISION_SCHEMA:
        raise ValueError("unsupported face-gallery candidate decision schema")
    if str(decision_payload.get("candidate_review_sha256") or "") != review_sha:
        raise ValueError("candidate decisions do not match candidate review")
    reviewer = str(decision_payload.get("reviewer") or "").strip()
    if not reviewer:
        raise ValueError("candidate decision reviewer is required")

    expected: dict[tuple[str, str], Mapping[str, Any]] = {}
    for raw in candidate_review.get("observations") or []:
        local_player_id = str(raw.get("local_player_id") or "").strip()
        segment_id = str(raw.get("segment_id") if raw.get("segment_id") is not None else "")
        key = (segment_id, local_player_id)
        if not local_player_id or key in expected:
            raise ValueError("candidate review observation keys must be non-empty and unique")
        expected[key] = raw
    if not expected:
        raise ValueError("candidate review has no observations")

    consumed: set[tuple[str, str]] = set()
    sealed_decisions: list[dict[str, Any]] = []
    for raw in decision_payload.get("observations") or []:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate decisions observations must be objects")
        local_player_id = str(raw.get("local_player_id") or "").strip()
        segment_id = str(raw.get("segment_id") if raw.get("segment_id") is not None else "")
        key = (segment_id, local_player_id)
        if key not in expected:
            raise ValueError(f"unknown candidate review observation: {segment_id}/{local_player_id}")
        if key in consumed:
            raise ValueError(f"candidate review observation decided more than once: {local_player_id}")
        decision = str(raw.get("decision") or "").strip().lower()
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"unsupported candidate decision: {decision}")
        person_id = str(raw.get("person_id") or "").strip() or None
        if decision == "confirmed":
            if person_id is None or roster.get(person_id) is None:
                raise ValueError(f"confirmed candidate must reference a roster person: {local_player_id}")
        elif person_id is not None:
            raise ValueError(f"non-confirmed candidate cannot contain person_id: {local_player_id}")
        sealed_decisions.append(
            {
                "local_player_id": local_player_id,
                "segment_id": raw.get("segment_id"),
                "decision": decision,
                "person_id": person_id,
                "review_note": str(raw.get("review_note") or "").strip(),
            }
        )
        consumed.add(key)
    missing = sorted(set(expected) - consumed)
    if missing:
        raise ValueError(f"candidate review decisions are not exhaustive: {missing}")

    output = {
        "schema_version": DECISION_SCHEMA,
        "candidate_review_sha256": review_sha,
        "source_role": "target_video_review_only",
        "benchmark_disjoint": False,
        "runtime_consumable": False,
        "identity_verified": False,
        "identity_assignment": "human_reviewed_not_formal_enrollment",
        "reviewer": reviewer,
        "observations": sealed_decisions,
        "confirmed_observation_count": sum(item["decision"] == "confirmed" for item in sealed_decisions),
        "rejected_observation_count": sum(item["decision"] == "rejected" for item in sealed_decisions),
        "unresolved_observation_count": sum(item["decision"] == "unresolved" for item in sealed_decisions),
        "decision_manifest_sha256": "",
    }
    output["decision_manifest_sha256"] = _canonical_sha256(output)
    return output


def _validated_review_sha(payload: Mapping[str, Any]) -> str:
    if payload.get("schema_version") != "agu.face-gallery-candidate-review.v1":
        raise ValueError("unsupported face-gallery candidate review schema")
    claimed = str(payload.get("review_sha256") or "").strip().lower()
    expected = _canonical_sha256({**dict(payload), "review_sha256": ""})
    if not claimed or claimed != expected:
        raise ValueError("candidate review hash mismatch")
    return claimed


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    args = parse_args()
    candidate_review = json.loads(args.candidate_review.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    roster = load_face_display_roster(args.roster)
    sealed = seal_candidate_decisions(candidate_review, decisions, roster)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sealed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision_manifest_sha256": sealed["decision_manifest_sha256"],
                "confirmed_observation_count": sealed["confirmed_observation_count"],
                "rejected_observation_count": sealed["rejected_observation_count"],
                "unresolved_observation_count": sealed["unresolved_observation_count"],
                "runtime_consumable": sealed["runtime_consumable"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
