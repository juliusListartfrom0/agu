"""Pure diagnostic profile checks; no execution, admission or network configuration."""

import copy
import re
from typing import Any

from scripts.probe_noapple_runner import ProbeError, validate_inspection

_PROFILES = {
    "worker": ("none", 4),
    "positive_vm": ("host", 4),
    "positive_peer": ("peer", 4),
    "listener_vm": ("host", 30),
    "listener_peer": ("none", 30),
}


def _hex(value: object, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def validate_network_profile(
    data: dict[str, Any],
    cid: str,
    nonce: str,
    image: str,
    *,
    role: str,
    server_id: str = "",
) -> None:
    """Validate a controller-selected role without rewriting original evidence.

    The caller must authenticate the peer server's ownership and liveness before
    selecting its ID. An inspection match alone does not establish either fact.
    All roles use the existing resource-probe name agu-resource-<nonce>-baseline;
    the controller assigns a unique nonce per object. Names prove ownership,
    not roles: actual network and timeout must match the selected role below.
    No caller-supplied ignored fields or security-label exceptions are supported.
    """
    if not isinstance(role, str) or role not in _PROFILES:
        raise ProbeError("unknown diagnostic role")
    if not (
        _hex(cid, 64)
        and _hex(nonce, 32)
        and isinstance(image, str)
        and image.startswith("sha256:")
        and _hex(image[7:], 64)
    ):
        raise ProbeError("exact container, nonce and immutable image identifiers required")
    network, timeout = _PROFILES[role]
    if role == "positive_peer":
        if not _hex(server_id, 64) or server_id == cid:
            raise ProbeError("distinct exact peer server ID required")
        network = "container:" + server_id
    elif server_id != "":
        raise ProbeError("peer server is not permitted for this role")
    try:
        host = data["HostConfig"]
        actual_timeout = data["Config"]["Timeout"]
        matches = (
            host["NetworkMode"] == network
            and type(actual_timeout) is int
            and actual_timeout == timeout
            and host["PortBindings"] in ({}, None)
        )
    except (KeyError, TypeError):
        matches = False
    if not matches:
        raise ProbeError("diagnostic role, network, timeout or published ports mismatch")

    # Only two fixed, already-validated role differences are projected. All
    # original security/mount/resource constraints still apply to every role.
    baseline = copy.deepcopy(data)
    baseline["HostConfig"]["NetworkMode"] = "none"
    baseline["Config"]["Timeout"] = 4
    validate_inspection(baseline, cid, nonce, "baseline", image)
