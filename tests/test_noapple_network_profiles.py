"""Trusted controls must never be accepted as original isolated workers."""

import copy

import pytest

from scripts.noapple_network_profiles import validate_network_profile
from scripts.probe_noapple_runner import ProbeError

CID, NONCE, IMAGE, SERVER = "b" * 64, "a" * 32, "sha256:" + "c" * 64, "d" * 64


@pytest.fixture
def inspection():
    return {
        "Id": CID,
        "Name": f"agu-resource-{NONCE}-baseline",
        "Image": IMAGE.removeprefix("sha256:"),
        "Config": {"User": "65534:65534", "Timeout": 4, "Labels": {"io.agu.resource-probe": NONCE}},
        "Mounts": [],
        "HostConfig": {
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "Memory": 134217728,
            "MemorySwap": 134217728,
            "PidsLimit": 32,
            "CpuQuota": 100000,
            "CpuPeriod": 100000,
            "Binds": [],
            "SecurityOpt": ["no-new-privileges"],
            "PortBindings": {},
            "Tmpfs": {"/tmp": "rw,nosuid,nodev,noexec,size=8m,rprivate,tmpcopyup"},
        },
    }


@pytest.mark.parametrize(
    ("role", "network", "timeout", "server"),
    [
        ("worker", "none", 4, ""),
        ("positive_vm", "host", 4, ""),
        ("positive_peer", "container:" + SERVER, 4, SERVER),
        ("listener_vm", "host", 30, ""),
        ("listener_peer", "none", 30, ""),
    ],
)
def test_exact_profiles_pass_without_mutating_evidence(inspection, role, network, timeout, server):
    inspection["HostConfig"]["NetworkMode"] = network
    inspection["Config"]["Timeout"] = timeout
    before = copy.deepcopy(inspection)
    validate_network_profile(inspection, CID, NONCE, IMAGE, role=role, server_id=server)
    assert inspection == before


@pytest.mark.parametrize("network", ["host", "bridge", "container:" + SERVER, None])
def test_worker_never_accepts_shared_network(inspection, network):
    inspection["HostConfig"]["NetworkMode"] = network
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="worker")


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("HostConfig", "SecurityOpt", ["no-new-privileges", "label=disable"]),
        ("HostConfig", "SecurityOpt", ["no-new-privileges", "label=level:s0:c1,c2"]),
        ("HostConfig", "PortBindings", {"80/tcp": [{"HostPort": "8080"}]}),
        ("HostConfig", "PortBindings", []),
        ("HostConfig", "Binds", ["/host:/data:ro"]),
        ("HostConfig", "CapAdd", ["SYS_ADMIN"]),
        ("HostConfig", "Memory", 268435456),
        ("HostConfig", "Privileged", True),
        ("Config", "Timeout", 30),
        ("Config", "Timeout", 4.0),
        ("Config", "User", "0:0"),
    ],
)
def test_worker_rejects_control_or_security_drift(inspection, section, key, value):
    inspection[section][key] = value
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="worker")


@pytest.mark.parametrize("role", ["", "host", "positive", None, [], {}])
def test_unknown_role_fails_closed(inspection, role):
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role=role)


@pytest.mark.parametrize("server", ["", "short", "../server", "G" * 64, CID, None])
def test_peer_control_requires_exact_distinct_server_id(inspection, server):
    # Match the candidate so network mismatch cannot mask the ID guard.
    inspection["HostConfig"]["NetworkMode"] = "container:" + str(server)
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="positive_peer", server_id=server)


def test_peer_control_requires_network_bound_to_expected_server(inspection):
    inspection["HostConfig"]["NetworkMode"] = "container:" + SERVER
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="positive_peer", server_id="e" * 64)
    inspection["HostConfig"]["NetworkMode"] = "container:" + "e" * 64
    validate_network_profile(inspection, CID, NONCE, IMAGE, role="positive_peer", server_id="e" * 64)


@pytest.mark.parametrize("data", [None, [], {}, {"HostConfig": []}])
def test_malformed_inspection_fails_closed(data):
    with pytest.raises(ProbeError):
        validate_network_profile(data, CID, NONCE, IMAGE, role="worker")


def test_extra_server_or_missing_port_evidence_is_rejected(inspection):
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="worker", server_id=SERVER)
    del inspection["HostConfig"]["PortBindings"]
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="worker")


@pytest.mark.parametrize(
    "role,network,timeout",
    [
        ("worker", "none", 4),
        ("positive_vm", "host", 4),
        ("positive_peer", "container:" + SERVER, 4),
        ("listener_vm", "host", 30),
        ("listener_peer", "none", 30),
    ],
)
@pytest.mark.parametrize("drift", ["mount", "label", "privileged", "wrong_image"])
def test_every_profile_preserves_security_checks(inspection, role, network, timeout, drift):
    inspection["HostConfig"]["NetworkMode"] = network
    inspection["Config"]["Timeout"] = timeout
    if drift == "mount":
        inspection["Mounts"] = [{"Source": "/host", "Destination": "/data"}]
    elif drift == "label":
        inspection["HostConfig"]["SecurityOpt"].append("label=disable")
    elif drift == "privileged":
        inspection["HostConfig"]["Privileged"] = True
    else:
        inspection["Image"] = "e" * 64
    original = copy.deepcopy(inspection)
    with pytest.raises(ProbeError):
        validate_network_profile(
            inspection,
            CID,
            NONCE,
            IMAGE,
            role=role,
            server_id=SERVER if role == "positive_peer" else "",
        )
    assert inspection == original


@pytest.fixture(
    params=[
        ("worker", "none", 4, ""),
        ("positive_vm", "host", 4, ""),
        ("positive_peer", "container:" + SERVER, 4, SERVER),
        ("listener_vm", "host", 30, ""),
        ("listener_peer", "none", 30, ""),
    ]
)
def profile_inspection(inspection, request):
    role, network, timeout, server = request.param
    inspection["HostConfig"]["NetworkMode"] = network
    inspection["Config"]["Timeout"] = timeout
    return inspection, {"role": role, "server_id": server}


@pytest.mark.parametrize("ports", [{"80/tcp": [{"HostPort": "8080"}]}, [], "", "missing"])
def test_every_profile_rejects_published_or_invalid_ports(profile_inspection, ports):
    inspection, kwargs = profile_inspection
    if ports == "missing":
        del inspection["HostConfig"]["PortBindings"]
    else:
        inspection["HostConfig"]["PortBindings"] = ports
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, **kwargs)


@pytest.mark.parametrize(
    "role,network,timeout",
    [
        ("worker", "none", 4),
        ("positive_vm", "host", 4),
        ("listener_vm", "host", 30),
        ("listener_peer", "none", 30),
    ],
)
def test_every_nonpeer_role_rejects_extra_server(inspection, role, network, timeout):
    inspection["HostConfig"]["NetworkMode"] = network
    inspection["Config"]["Timeout"] = timeout
    with pytest.raises(ProbeError, match="peer server is not permitted"):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role=role, server_id=SERVER)


def test_every_profile_accepts_null_port_bindings(profile_inspection):
    inspection, kwargs = profile_inspection
    inspection["HostConfig"]["PortBindings"] = None
    validate_network_profile(inspection, CID, NONCE, IMAGE, **kwargs)


def test_name_is_owned_identity_not_role_authority(profile_inspection):
    inspection, kwargs = profile_inspection
    validate_network_profile(inspection, CID, NONCE, IMAGE, **kwargs)
    if kwargs["role"] != "worker":
        with pytest.raises(ProbeError):
            validate_network_profile(inspection, CID, NONCE, IMAGE, role="worker")
    inspection["Name"] = f"agu-resource-{NONCE}-{kwargs['role']}"
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, **kwargs)


@pytest.mark.parametrize(
    "cid,nonce,image",
    [
        ("bad", NONCE, IMAGE),
        (CID, "bad", IMAGE),
        (CID, NONCE, "latest"),
        (None, NONCE, IMAGE),
        (CID, None, IMAGE),
        (CID, NONCE, None),
    ],
)
def test_invalid_expected_identity_is_rejected(inspection, cid, nonce, image):
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, cid, nonce, image, role="worker")


def test_worker_cannot_be_relabelled_as_positive_without_actual_network_change(inspection):
    with pytest.raises(ProbeError):
        validate_network_profile(inspection, CID, NONCE, IMAGE, role="positive_vm")
