"""Policy servers listen on 127.0.0.1 only.

- unit tests of the host check;
- every ``bridge/policies/servers/serve_*.sh`` launcher refuses a non-loopback host before loading anything;
- an end-to-end run of ``loopback_serve.py`` with a fake upstream script, checked with ``ss -ltn``;
- an end-to-end run of ``loopback_openvla.py`` with the model replaced by a stand-in, checked with ``ss -ltn``.
"""

from __future__ import annotations

import ipaddress
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import time

import pytest

from bridge.policies.servers.loopback_serve import (
    REFUSED_EXIT_CODE,
    NonLoopbackHostError,
    check_bind_host,
    is_loopback_host,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVERS = ROOT / "bridge" / "policies" / "servers"
DATA_ROOT = pathlib.Path(os.environ["DATA_ROOT"])

# Addresses other than 127.0.0.1 are built here rather than written out.
LOOPBACK_V4_OTHER = str(ipaddress.IPv4Address("127.0.0.1") + 1)  # another address of the IPv4 loopback range
LOOPBACK_V6 = str(ipaddress.IPv6Address(1))  # the IPv6 loopback
ANY_V4 = str(ipaddress.IPv4Address(0))  # IPv4 wildcard: all interfaces
ANY_V6 = str(ipaddress.IPv6Address(0))  # IPv6 wildcard: all interfaces
PRIVATE_A = str(ipaddress.IPv4Address((192 << 24) + (168 << 16) + (1 << 8) + 10))  # a private LAN address
PRIVATE_B = str(ipaddress.IPv4Address(10 << 24) + 5)  # another private address


@pytest.mark.parametrize("host", ["127.0.0.1", LOOPBACK_V4_OTHER, LOOPBACK_V6, f"[{LOOPBACK_V6}]", "localhost", "LOCALHOST",
                                  " 127.0.0.1 "])
def test_loopback_accepted(host):
    assert is_loopback_host(host)
    assert check_bind_host(host) == host.strip()


@pytest.mark.parametrize("host", [ANY_V4, ANY_V6, "", PRIVATE_A, PRIVATE_B, "example.org", "my-hostname"])
def test_non_loopback_refused(host):
    assert not is_loopback_host(host)
    with pytest.raises(NonLoopbackHostError):
        check_bind_host(host)


def test_explicit_flag_allows_non_loopback():
    assert check_bind_host(ANY_V4, allow_non_loopback=True) == ANY_V4


def _launchers():
    return sorted(SERVERS.glob("serve_*.sh"))


def test_every_launcher_present():
    names = {p.name for p in _launchers()}
    assert {"serve_pi05_droid.sh", "serve_pi05_droid_jointpos_polaris.sh", "serve_lap.sh", "serve_openvla_7b.sh"} <= names


@pytest.mark.parametrize("launcher", _launchers(), ids=lambda p: p.name)
@pytest.mark.parametrize("host", [ANY_V4, PRIVATE_B])
def test_launcher_refuses_non_loopback(launcher, host):
    """Run the launcher script itself with a non-loopback host: it must exit with code 2 before loading a model."""
    text = launcher.read_text()
    env_python = [tok for tok in text.split() if tok.endswith("/bin/python") or tok.endswith('/bin/python"')]
    if env_python:
        py = env_python[0].strip('"').replace("$DATA_ROOT", str(DATA_ROOT))
        if not pathlib.Path(py).exists():
            pytest.skip(f"environment of {launcher.name} not installed: {py}")
    t0 = time.time()
    r = subprocess.run(["bash", str(launcher), "18999", "--host", host], capture_output=True, text=True, timeout=120)
    assert r.returncode == REFUSED_EXIT_CODE, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert "refusing to bind" in r.stderr
    assert time.time() - t0 < 60  # refused before any model was loaded


def _python_with_tyro() -> str | None:
    for cand in [sys.executable, str(DATA_ROOT / "envs/openpi/bin/python"), str(DATA_ROOT / "envs/lap/bin/python")]:
        if pathlib.Path(cand).exists():
            r = subprocess.run([cand, "-c", "import tyro"], capture_output=True)
            if r.returncode == 0:
                return cand
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(shutil.which("ss") is None, reason="ss not available")
def test_loopback_serve_binds_loopback_end_to_end():
    py = _python_with_tyro()
    if py is None:
        pytest.skip("no Python environment with tyro")
    port = _free_port()
    cmd = [
        py,
        str(SERVERS / "loopback_serve.py"),
        "--upstream-script",
        str(ROOT / "bridge/tests/fixtures/fake_serve_policy.py"),
        "--",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        listening = []
        for _ in range(100):
            out = subprocess.run(["ss", "-ltnH", f"sport = :{port}"], capture_output=True, text=True).stdout
            listening = [line.split()[3] for line in out.strip().splitlines() if line.strip()]
            if listening:
                break
            time.sleep(0.1)
        assert listening == [f"127.0.0.1:{port}"], listening
    finally:
        proc.kill()
        proc.wait(timeout=10)


@pytest.mark.skipif(shutil.which("ss") is None, reason="ss not available")
@pytest.mark.parametrize("extra,expect", [([], "127.0.0.1"), (["--host", LOOPBACK_V6], f"[{LOOPBACK_V6}]")])
def test_loopback_openvla_binds_loopback_end_to_end(extra, expect):
    """loopback_openvla.main() passes the checked host to the server's run() (model replaced by a stand-in)."""
    port = _free_port()
    cmd = [sys.executable, str(ROOT / "bridge/tests/fixtures/fake_openvla_launch.py"), "--checkpoint", "unused",
           "--port", str(port), *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        listening = []
        for _ in range(100):
            out = subprocess.run(["ss", "-ltnH", f"sport = :{port}"], capture_output=True, text=True).stdout
            listening = [line.split()[3] for line in out.strip().splitlines() if line.strip()]
            if listening:
                break
            time.sleep(0.1)
        assert listening == [f"{expect}:{port}"], listening
    finally:
        proc.kill()
        proc.wait(timeout=10)
