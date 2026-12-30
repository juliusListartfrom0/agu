"""Draft and publication are different capabilities. The local server imports neither."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from app.config import Settings

from .store import Store, key
from .transport import WorkflowMCP

FIELDS = ("points", "rebounds", "assists", "steals", "blocks")


def prepare(store, game, match_id, score, match_date, team_names):
    """Redact local paths and free text. Keep unobserved counters null."""
    key(match_id)
    r = store.report(game, score, detail=True)
    r["bindings"] = {name: pid for name, pid in r["bindings"].items() if name in r["actors"]}
    rows = []
    for player, c in sorted(r["players"].items()):
        side = next(k.split("/")[0] for k, v in r["bindings"].items() if v == player)
        rows.append({"playerId": player, "side": side, "played": True, **{k: c.get(k) for k in FIELDS}})
    for source in r["sources"]:
        source["excluded"] = bool(source["excluded"])
    for review in r["reviews"]:
        if "reads" in review:
            review["reads"].sort(key=lambda span: span["first"])
    for f in r["facts"]:
        f.pop("reason")
    package = {
        "matchId": match_id,
        "matchDate": match_date,
        "teamNames": team_names,
        "score": score,
        "rows": rows,
        "analysis": r,
    }
    return package


class Gateway:
    def __init__(self, cfg, transport=None):
        url = urlsplit(cfg.handoff_url)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not cfg.handoff_token
            or not cfg.handoff_environment
        ):
            raise ValueError("configure a fixed HTTPS gateway, environment and authorized operator")
        self.cfg = cfg
        self.transport = transport

    def send(self, action: str, **args):
        body = dict(environment=self.cfg.handoff_environment, action=action, **args)
        with httpx.Client(transport=self.transport, timeout=20, follow_redirects=False) as client:
            response = client.post(
                self.cfg.handoff_url, json=body, headers={"Authorization": "Bearer " + self.cfg.handoff_token}
            )
        if response.status_code != 200:
            raise ValueError(f"handoff failed ({response.status_code}), check receipt before retry")
        data = response.json()
        if data.get("environment") != self.cfg.handoff_environment or not data.get("ok"):
            raise ValueError("invalid handoff receipt")
        return data["result"]


def sync(gateway, package):
    """Private content-addressed chunks. A final manifest is the completion marker."""
    raw = json.dumps(package, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    import base64

    chunks = [base64.b64encode(raw[i : i + 48000]).decode() for i in range(0, len(raw), 48000)]
    if len(chunks) > 128:
        raise ValueError("draft exceeds limit")
    for i, data in enumerate(chunks):
        gateway.send("chunk", draft=digest, index=i, data=data)
    result = gateway.send("seal", draft=digest, count=len(chunks))
    if result.get("draft") != digest:
        raise ValueError("draft digest mismatch")
    return result


def handoff_server(cfg: Settings):
    server = WorkflowMCP("AGU results handoff", log_level="WARNING")
    gateway = Gateway(cfg)
    root = Path(cfg.workflow_root)
    if not (root / "review.db").is_file():
        raise ValueError("local ledger not found")
    store = Store(root, root)

    @server.tool()
    def find_matches(match_date: str) -> dict[str, Any]:
        """Find same-date candidates. Date alone does not establish identity."""
        return gateway.send("find", matchDate=match_date)

    @server.tool()
    def match_roster(match_id: str) -> dict[str, Any]:
        """Read candidate IDs and nicknames for one authorized match. Attendance is unverified."""
        return gateway.send("roster", matchId=key(match_id))

    @server.tool()
    def save_private_draft(
        game: str, match_id: str, match_date: str, team_names: list[str], score: list[int] | None = None
    ) -> dict[str, Any]:
        """Explicit private sync. Dates use YYYY-MM-DD, scores and teams are home then away."""
        return sync(gateway, prepare(store, game, match_id, score, match_date, team_names))

    @server.tool()
    def preview_changes(draft: str) -> dict[str, Any]:
        """Read current revision and changes. No public writes."""
        return gateway.send("preview", draft=draft)

    @server.tool()
    def publish_game(
        draft: str, expected_digest: str, request_id: str, confirm_complete_game: Literal[True]
    ) -> dict[str, Any]:
        """Publish only an authorized complete game after preview, using its digest and a unique request ID."""
        return gateway.send(
            "publish", draft=draft, expected=expected_digest, requestId=key(request_id), complete=confirm_complete_game
        )

    @server.tool()
    def read_receipt(request_id: str) -> dict[str, Any]:
        """Read committed revision and verify projected rows. Do this first on timeout."""
        return gateway.send("receipt", requestId=key(request_id))

    @server.tool()
    def rollback_revision(published_request: str, request_id: str) -> dict[str, Any]:
        """Explicitly restore the previous snapshot if there have been no intervening edits."""
        return gateway.send("rollback", published=key(published_request), requestId=key(request_id))

    return server
