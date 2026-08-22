#!/usr/bin/env python3
"""Seal exhaustive, anonymous review decisions for target-video face clusters."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

_IDENTITY_FIELDS = {"person_id", "team_id", "jersey_number", "player_id"}
_REVIEW_STATUSES = {"candidate_same_person", "unresolved"}


def seal_target_face_review(
    candidate_payload: Mapping[str, Any],
    decision_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Seal anonymous cluster groups without creating a roster identity."""

    _validate_target_candidates(candidate_payload)
    candidate_sha256 = _validated_manifest_sha(candidate_payload, "candidate")
    if decision_payload.get("schema_version") != "agu.target-face-review-decisions.v1":
        raise ValueError("unsupported target face review decision schema")
    if decision_payload.get("candidate_manifest_sha256") != candidate_sha256:
        raise ValueError("target face review candidate manifest does not match")
    reviewer = str(decision_payload.get("reviewer") or "").strip()
    if not reviewer:
        raise ValueError("target face review reviewer is required")
    if _IDENTITY_FIELDS.intersection(decision_payload):
        raise ValueError("target face review decisions cannot contain identity fields")

    clusters = {
        str(item.get("cluster_id") or ""): item
        for item in candidate_payload.get("clusters") or []
    }
    if not clusters or "" in clusters or len(clusters) != len(candidate_payload.get("clusters") or []):
        raise ValueError("target face candidate cluster IDs must be non-empty and unique")

    consumed: set[str] = set()
    anonymous_groups: list[dict[str, Any]] = []
    for raw_group in decision_payload.get("groups") or []:
        if not isinstance(raw_group, Mapping):
            raise ValueError("target face review groups must be mappings")
        if _IDENTITY_FIELDS.intersection(raw_group):
            raise ValueError("target face review groups cannot contain identity fields")
        group_id = str(raw_group.get("anonymous_group_id") or "").strip()
        if not group_id:
            raise ValueError("anonymous group IDs must be non-empty")
        if any(group_id == group["anonymous_group_id"] for group in anonymous_groups):
            raise ValueError(f"anonymous group reviewed more than once: {group_id}")
        status = str(raw_group.get("review_status") or "").strip()
        if status not in _REVIEW_STATUSES:
            raise ValueError(f"unsupported target face review status: {status}")
        cluster_ids = [str(value).strip() for value in raw_group.get("cluster_ids") or []]
        if not cluster_ids:
            raise ValueError(f"anonymous group has no clusters: {group_id}")
        _claim_clusters(cluster_ids, clusters=clusters, consumed=consumed)
        anonymous_groups.append(
            {
                "anonymous_group_id": group_id,
                "cluster_ids": cluster_ids,
                "review_status": status,
            }
        )

    rejected_cluster_ids = [
        str(value).strip() for value in decision_payload.get("rejected_cluster_ids") or []
    ]
    _claim_clusters(rejected_cluster_ids, clusters=clusters, consumed=consumed)
    missing = sorted(set(clusters) - consumed)
    if missing:
        raise ValueError(f"target face review is not exhaustive: {missing}")

    output: dict[str, Any] = {
        "schema_version": "agu.target-face-review.v1",
        "source_role": "target_video_review_only",
        "benchmark_disjoint": False,
        "runtime_consumable": False,
        "identity_verified": False,
        "identity_assignment": "none",
        "producer": "agu_target_face_review",
        "reviewer": reviewer,
        "source_candidate_manifest_sha256": candidate_sha256,
        "anonymous_groups": anonymous_groups,
        "rejected_cluster_ids": rejected_cluster_ids,
        "manifest_sha256": "",
    }
    output["manifest_sha256"] = _canonical_sha256(output)
    return output


def _validate_target_candidates(candidate_payload: Mapping[str, Any]) -> None:
    if candidate_payload.get("schema_version") != "agu.face-enrollment-candidates.v1":
        raise ValueError("unsupported face enrollment candidate schema")
    if candidate_payload.get("source_role") != "target_video_review_only":
        raise ValueError("target face review requires target-video candidates")
    if candidate_payload.get("benchmark_disjoint") is not False:
        raise ValueError("target face review requires non-disjoint candidates")
    if (
        candidate_payload.get("runtime_consumable") is not False
        or candidate_payload.get("identity_verified") is not False
        or candidate_payload.get("identity_assignment") != "none"
    ):
        raise ValueError("target face candidates must remain anonymous and review-only")


def _validated_manifest_sha(payload: Mapping[str, Any], label: str) -> str:
    claimed = str(payload.get("manifest_sha256") or "")
    expected = _canonical_sha256({**dict(payload), "manifest_sha256": ""})
    if not claimed or claimed != expected:
        raise ValueError(f"{label} manifest hash mismatch")
    return claimed


def _claim_clusters(
    cluster_ids: list[str],
    *,
    clusters: Mapping[str, Any],
    consumed: set[str],
) -> None:
    for cluster_id in cluster_ids:
        if not cluster_id or cluster_id not in clusters:
            raise ValueError(f"unknown target face cluster: {cluster_id}")
        if cluster_id in consumed:
            raise ValueError(f"target face cluster reviewed more than once: {cluster_id}")
        consumed.add(cluster_id)


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    reviewed = seal_target_face_review(candidates, decisions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(reviewed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "manifest_sha256": reviewed["manifest_sha256"],
                "source_candidate_manifest_sha256": reviewed["source_candidate_manifest_sha256"],
                "anonymous_group_count": len(reviewed["anonymous_groups"]),
                "rejected_cluster_count": len(reviewed["rejected_cluster_ids"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
