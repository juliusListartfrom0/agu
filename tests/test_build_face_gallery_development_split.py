from __future__ import annotations

from pathlib import Path

from scripts.build_face_gallery_development_split import build_development_split


def _annotated_payload(tmp_path: Path, prefix: str, person_count: int, sample_count: int):
    persons = []
    for person_index in range(person_count):
        samples = []
        for sample_index in range(sample_count):
            path = tmp_path / f"{prefix}-{person_index}-{sample_index}.jpg"
            path.write_bytes(f"{prefix}-{person_index}-{sample_index}".encode())
            samples.append({"path": str(path)})
        persons.append(
            {
                "person_id": f"{prefix}-{person_index}",
                "team_id": prefix,
                "samples": samples,
            }
        )
    return {
        "schema_version": "agu.annotated-face-list.v1",
        "benchmark_disjoint": True,
        "persons": persons,
    }


def test_build_development_split_is_sample_disjoint(tmp_path: Path):
    known = _annotated_payload(tmp_path, "known", person_count=10, sample_count=6)
    unknown = _annotated_payload(tmp_path, "unknown", person_count=20, sample_count=2)

    gallery, queries, source_sha256 = build_development_split(
        known,
        [unknown],
        known_manifest_sha256="a" * 64,
        unknown_manifest_sha256s=["b" * 64],
    )

    assert len(gallery["persons"]) == 10
    assert len(queries) == 40
    assert sum(query["expected_person_id"] is not None for query in queries) == 20
    assert sum(query["expected_person_id"] is None for query in queries) == 20
    assert len(source_sha256) == 64

    gallery_paths = {
        sample["path"]
        for person in gallery["persons"]
        for sample in person["samples"]
    }
    query_paths = {
        sample["path"]
        for query in queries
        for sample in query["samples"]
    }
    assert gallery_paths.isdisjoint(query_paths)


def test_build_development_split_rejects_insufficient_unknowns(tmp_path: Path):
    known = _annotated_payload(tmp_path, "known", person_count=10, sample_count=6)
    unknown = _annotated_payload(tmp_path, "unknown", person_count=19, sample_count=2)

    try:
        build_development_split(
            known,
            [unknown],
            known_manifest_sha256="a" * 64,
            unknown_manifest_sha256s=["b" * 64],
        )
    except ValueError as error:
        assert "20 known and 20 unknown" in str(error)
    else:
        raise AssertionError("insufficient unknown queries must fail closed")
