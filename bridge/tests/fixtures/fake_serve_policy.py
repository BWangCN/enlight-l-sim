"""Stand-in for an upstream ``scripts/serve_policy.py`` (test fixture for loopback_serve.py).

It exposes the names the launcher uses (``Args``, ``create_policy``, ``_policy.PolicyRecorder``,
``websocket_policy_server.WebsocketPolicyServer``). The fake server binds a plain TCP socket on the host
and port it is given and then sleeps, so a test can look at the bound address with ``ss -ltn``.
"""

import dataclasses
import socket
import time
import types


@dataclasses.dataclass
class Args:
    port: int = 8000
    record: bool = False


class _FakePolicy:
    metadata = {"fake": True}


def create_policy(args: Args) -> _FakePolicy:
    return _FakePolicy()


_policy = types.SimpleNamespace(PolicyRecorder=lambda policy, path: policy)


class _FakeServer:
    def __init__(self, policy, host, port, metadata):
        self.host, self.port = host, port

    def serve_forever(self):
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        s = socket.socket(family, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(1)
        print(f"FAKE_SERVER_LISTENING {self.host}:{self.port}", flush=True)
        while True:
            time.sleep(0.5)


websocket_policy_server = types.SimpleNamespace(WebsocketPolicyServer=_FakeServer)
