"""Test driver for bridge/policies/servers/loopback_openvla.py: its main() with the model replaced by a stand-in whose
run(host, port) listens on a plain TCP socket, so that `ss -ltn` shows which address main() passed on.
Usage: python fake_openvla_launch.py <loopback_openvla.py arguments>
"""

import pathlib
import socket
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "policies" / "servers"))
import loopback_openvla  # noqa: E402


class _FakeServer:
    attn_implementation = "none"

    def __init__(self, path):
        self.path = path

    def run(self, host, port):
        s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen()
        time.sleep(60)


loopback_openvla.load_upstream_module = lambda path: None
loopback_openvla.make_server_class = lambda deploy: _FakeServer
sys.exit(loopback_openvla.main(sys.argv[1:]))
