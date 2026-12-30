"""Generate a private, synthetic two-second example. Never open a live ledger."""

from fractions import Fraction
from pathlib import Path

import av

from .export import export_review
from .facts import Fact, Review
from .review import ReviewReader
from .store import Store


def demo(destination: Path):
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    media = destination / "media"
    media.mkdir()
    with av.open(str(media / "synthetic.mkv"), "w") as output:
        stream = output.add_stream("ffv1", rate=10)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 160, 90, "yuv420p"
        for i in range(20):
            frame = av.VideoFrame(160, 90, format="yuv420p")
            for plane, level in zip(frame.planes, (32 + 9 * i, 128, 128), strict=True):
                plane.update(bytes([level]) * plane.buffer_size)
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    store = Store(destination / "state", media)
    store.create("demo", "synthetic")
    store.register("demo", "synthetic.mkv", 1, 1, 1)
    claim = store.claim("demo")["claim"]
    evidence = store.evidence(claim)
    example = Fact(id="example", frame=3, kind="shot", team="home", reason="Synthetic pending example only")
    store.commit(
        claim,
        Review(
            reviewer="fixture",
            origin="historical",
            disposition="uncertain",
            facts=[example],
            evidence=evidence["sha256"],
        ),
    )
    return export_review(store, ReviewReader(store).read("demo"))
