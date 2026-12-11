"""Loopback-only launcher for the upstream openpi-style policy servers.

The upstream scripts ``openpi@215abfb scripts/serve_policy.py`` and ``lap@3958d14 scripts/serve_policy.py``
hard-code the wildcard address (all interfaces) in ``main()``, so every interface of the machine accepts
connections. This launcher does not edit them. It loads the upstream script as a module (its
``if __name__ == "__main__"`` block does not run), parses the upstream command line with the upstream
``Args`` class, and repeats the upstream ``main()`` with one change: the server binds ``--host``,
127.0.0.1 by default.

A non-loopback host is refused (exit code 2, before anything is loaded) unless ``--allow-non-loopback``
is given.

Usage (normally through ``serve_pi05_droid.sh`` / ``serve_pi05_droid_jointpos_polaris.sh`` / ``serve_lap.sh``)::

    python loopback_serve.py --upstream-script <dir>/scripts/serve_policy.py [--host 127.0.0.1]
        [--allow-non-loopback] -- <upstream serve_policy arguments>

The checks are importable without any upstream package (``check_bind_host``), so the bridge test suite
can test them in the bridge environment.
"""

from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import logging
import sys

DEFAULT_HOST = "127.0.0.1"
REFUSED_EXIT_CODE = 2


class NonLoopbackHostError(ValueError):
    """Raised for a bind address other than the loopback interface."""


def is_loopback_host(host: str) -> bool:
    """True for loopback IP literals (IPv4 127.x.x.x and the IPv6 loopback) and the name ``localhost``.

    Other names are not resolved: a name is accepted only if it is literally ``localhost``.
    The wildcard addresses (all interfaces, IPv4 and IPv6) and the empty string are not loopback.
    """
    if host is None:
        return False
    h = host.strip()
    if h.lower() == "localhost":
        return True
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def check_bind_host(host: str, allow_non_loopback: bool = False) -> str:
    """Return ``host`` if a policy server may bind it, else raise :class:`NonLoopbackHostError`."""
    if is_loopback_host(host):
        return host.strip()
    if allow_non_loopback:
        logging.warning(
            "Binding the policy server to the NON-loopback address %r because --allow-non-loopback was "
            "given: other machines may be able to connect.",
            host,
        )
        return host.strip()
    raise NonLoopbackHostError(
        f"refusing to bind a policy server to {host!r}: only loopback addresses (127.0.0.1, the IPv6 loopback, "
        "localhost) are allowed. Pass --allow-non-loopback to override explicitly."
    )


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" in argv:
        i = argv.index("--")
        own, rest = argv[:i], argv[i + 1 :]
    else:
        own, rest = argv, []
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--upstream-script", required=True, help="path of the upstream serve_policy.py")
    p.add_argument("--host", default=DEFAULT_HOST, help="address to bind (default 127.0.0.1)")
    p.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="explicitly allow a non-loopback address (exposes the server to other machines)",
    )
    return p.parse_args(own), rest


def load_upstream_module(path: str):
    """Import the upstream serve_policy.py as a module without running its __main__ block."""
    spec = importlib.util.spec_from_file_location("upstream_serve_policy", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    # Register before executing: tyro reads the docstrings of Args via inspect, which looks the class's
    # module up in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def serve(module, upstream_argv: list[str], host: str) -> None:
    """Upstream ``main(tyro.cli(Args))`` with the bind address replaced by ``host``.

    Mirrors main() of openpi@215abfb scripts/serve_policy.py (line 99; the same in lap@3958d14, line 92):
    create the policy, keep its metadata, wrap it in PolicyRecorder if --record, serve it.
    """
    import tyro

    args = tyro.cli(module.Args, args=upstream_argv)
    policy = module.create_policy(args)
    policy_metadata = policy.metadata
    if args.record:
        policy = module._policy.PolicyRecorder(policy, "policy_records")
    logging.info("Creating server bound to %s:%s (loopback launcher)", host, args.port)
    server = module.websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=host,
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    own, rest = _parse(sys.argv[1:] if argv is None else argv)
    try:
        host = check_bind_host(own.host, own.allow_non_loopback)
    except NonLoopbackHostError as e:
        print(f"loopback_serve: {e}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    module = load_upstream_module(own.upstream_script)
    serve(module, rest, host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
