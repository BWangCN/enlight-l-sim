"""Loopback-only launcher for openvla's REST policy server (openvla-7b).

openvla@c8f03f4 vla-scripts/deploy.py binds the wildcard address (all interfaces) by default (OpenVLAServer.run and
DeployConfig.host). This launcher checks --host before anything is imported: a non-loopback address is refused with
exit code 2 unless --allow-non-loopback is given. It then imports deploy.py as a module (its __main__ block does not
run) and serves a subclass of its OpenVLAServer:
  * __init__ is replaced. The upstream one loads with trust_remote_code=True (the checkpoint's own Python files) and
    attn_implementation="flash_attention_2". This one registers openvla's GitHub copies of those classes with the
    transformers Auto classes, as openvla_utils.get_vla does (prismatic/extern/hf), and loads with
    trust_remote_code=False and PyTorch SDPA attention (flash-attn is not installed in the openvla environment,
    setup/setup_openvla_env.sh). bridge/scripts/fetch_openvla_7b.py fetches the checkpoint's Python files as text;
    they equal the GitHub copies (processing_prismatic.py up to blank lines).
  * predict_action and run are the upstream ones; run gets the checked host.
The upstream files are not edited.
openvla's source tree: $OPENVLA_SRC, by default $DATA_ROOT/third_party/openvla.
Usage (openvla environment, bridge/policies/servers/serve_openvla_7b.sh):
    python loopback_openvla.py [--host 127.0.0.1] [--allow-non-loopback] --checkpoint <dir> [--port 8003]
"""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from loopback_serve import (  # noqa: E402  (stdlib-only sibling module)
    DEFAULT_HOST,
    REFUSED_EXIT_CODE,
    NonLoopbackHostError,
    check_bind_host,
    load_upstream_module,
)

OPENVLA_SRC = os.environ.get("OPENVLA_SRC") or os.path.join(os.environ.get("DATA_ROOT", ""), "third_party", "openvla")
DEFAULT_UPSTREAM = os.path.join(OPENVLA_SRC, "vla-scripts", "deploy.py")
ATTN = "sdpa"


def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True, help="local directory of openvla/openvla-7b")
    p.add_argument("--port", type=int, default=8003)
    p.add_argument("--host", default=DEFAULT_HOST, help="address to bind (default 127.0.0.1)")
    p.add_argument("--allow-non-loopback", action="store_true",
                   help="explicitly allow a non-loopback address (exposes the server to other machines)")
    p.add_argument("--upstream-script", default=DEFAULT_UPSTREAM, help="path of openvla's vla-scripts/deploy.py")
    return p.parse_args(argv)


def make_server_class(deploy):
    """Subclass of deploy.OpenVLAServer whose __init__ loads the model without remote code."""
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

    sys.path.insert(0, OPENVLA_SRC)
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    class LocalCodeOpenVLAServer(deploy.OpenVLAServer):
        def __init__(self, openvla_path: str, attn_implementation: str = ATTN) -> None:
            self.openvla_path, self.attn_implementation = openvla_path, attn_implementation
            self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            self.processor = AutoProcessor.from_pretrained(self.openvla_path, trust_remote_code=False)
            self.vla = AutoModelForVision2Seq.from_pretrained(
                self.openvla_path, attn_implementation=attn_implementation, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True, trust_remote_code=False).to(self.device)
            assert type(self.vla).__module__ == OpenVLAForActionPrediction.__module__, type(self.vla)

    return LocalCodeOpenVLAServer


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    args = _parse(sys.argv[1:] if argv is None else argv)
    try:
        host = check_bind_host(args.host, args.allow_non_loopback)
    except NonLoopbackHostError as e:
        print(f"loopback_openvla: {e}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    deploy = load_upstream_module(args.upstream_script)
    server = make_server_class(deploy)(args.checkpoint)
    logging.info("openvla server (%s attention, local code) bound to %s:%s (loopback launcher)",
                 server.attn_implementation, host, args.port)
    server.run(host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
