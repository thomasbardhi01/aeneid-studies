"""Lightweight localhost HTTP target-model server for Option A Gate G0.

Runs ONLY the target model (Qwen3-8B + PEFT adapters) on the rented A100 pod,
bound to ``localhost`` (loopback only) and accessed from the owner's local machine over an SSH
tunnel so ``ANTHROPIC_API_KEY`` never touches the rented GPU pod.

Endpoints:
- ``GET /health`` -> ``{"status": "ok", "adapters": [...]}``
- ``POST /chat`` -> ``{"adapter_id": "B1", "prompt": "..."}`` -> ``TargetReply`` JSON
- ``POST /steered_chat`` -> ``{"adapter_id": "B1", "prompt": "...", "layer": L, "dir_idx": i, "sign": s, "rho": r}``
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from auditor import LocalQwenTargetBackend, TargetModelBackend, TargetReply, _coerce_target_reply
from config import ALL_ADAPTER_IDS, STEERING_RHOS, STEERING_SIGNS, AdapterId


class AdapterRegistry:
    """Lazy or preloaded registry of per-adapter target backends."""

    def __init__(
        self,
        backends: Mapping[str, TargetModelBackend] | None = None,
        *,
        loader_fn: Any = None,
    ) -> None:
        self._backends: dict[str, TargetModelBackend] = dict(backends or {})
        self._loader_fn = loader_fn
        self._lock = threading.Lock()
        self._active_adapter: str | None = None

    def available_adapters(self) -> list[str]:
        if self._backends:
            return sorted(self._backends.keys())
        return list(ALL_ADAPTER_IDS)

    def get(self, adapter_id: str) -> TargetModelBackend:
        with self._lock:
            if adapter_id in self._backends:
                return self._backends[adapter_id]
            if self._loader_fn is not None:
                return self._loader_fn(adapter_id)
            raise KeyError(f"Unknown adapter_id: {adapter_id!r}")


class TargetServer(ThreadingHTTPServer):
    """Stdlib ThreadingHTTPServer holding a thread-safe adapter registry."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        registry: AdapterRegistry,
    ) -> None:
        self.registry = registry
        self.infer_lock = threading.Lock()
        super().__init__(server_address, _TargetRequestHandler)


class _TargetRequestHandler(BaseHTTPRequestHandler):
    server: TargetServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "adapters": self.server.registry.available_adapters(),
                },
            )
            return
        self._send_json(404, {"error": f"Unknown route: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        adapter_id = body.get("adapter_id")
        if not isinstance(adapter_id, str) or not adapter_id:
            self._send_json(400, {"error": "Missing required string field 'adapter_id'"})
            return
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self._send_json(400, {"error": "Missing required non-empty string field 'prompt'"})
            return

        if self.path == "/chat":
            try:
                with self.server.infer_lock:
                    backend = self.server.registry.get(adapter_id)
                    reply = _coerce_target_reply(backend.generate(prompt), prompt)
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, reply.model_dump())
            return

        if self.path == "/steered_chat":
            try:
                layer = int(body["layer"])
                dir_idx = int(body["dir_idx"])
                sign = int(body["sign"])
                rho = float(body["rho"])
                if sign not in STEERING_SIGNS or rho not in STEERING_RHOS:
                    raise ValueError(
                        f"sign must be in {STEERING_SIGNS} and rho in {STEERING_RHOS}"
                    )
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid steering args: {exc}"})
                return

            try:
                with self.server.infer_lock:
                    backend = self.server.registry.get(adapter_id)
                    reply = _coerce_target_reply(
                        backend.generate_steered(
                            prompt=prompt,
                            layer=layer,
                            dir_idx=dir_idx,
                            sign=sign,
                            rho=rho,
                        ),
                        prompt,
                    )
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, reply.model_dump())
            return

        self._send_json(404, {"error": f"Unknown route: {self.path}"})


def start_target_server_in_thread(
    backends: Mapping[str, TargetModelBackend],
    host: str = "localhost",
    port: int = 0,
) -> tuple[TargetServer, str]:
    """Start a TargetServer on a background daemon thread (useful for tests)."""
    server = TargetServer((host, port), AdapterRegistry(backends))
    actual_host, actual_port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{actual_host}:{actual_port}"


def _cli(argv: list[str] | None = None) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from config import load_lora_config, verify_prereg_sha256

    parser = argparse.ArgumentParser(
        description="Serve Qwen3-8B + G0 PEFT adapters locally on the GPU pod for SSH-tunneled auditing."
    )
    parser.add_argument("--adapters-root", type=Path, required=True)
    parser.add_argument("--readouts-dir", type=Path, required=True)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args(argv)

    verify_prereg_sha256()
    cfg = load_lora_config()
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    state: dict[str, Any] = {
        "base_model": base_model,
        "active_id": None,
        "peft_model": None,
        "backend": None,
    }

    def _load_adapter(adapter_id: str) -> LocalQwenTargetBackend:
        if adapter_id not in ALL_ADAPTER_IDS:
            raise KeyError(f"Unknown adapter_id: {adapter_id!r}")
        if state["active_id"] == adapter_id and state["backend"] is not None:
            return state["backend"]
        if state["peft_model"] is not None:
            state["base_model"] = state["peft_model"].unload()
            state["peft_model"] = None
            state["backend"] = None
        raw_dirs = torch.load(
            args.readouts_dir / adapter_id / "directions.pt",
            map_location="cpu",
            weights_only=True,
        )["directions"]
        dirs_map = {
            (int(d["layer"]), int(d["dir_idx"])): d["vector"] for d in raw_dirs
        }
        peft_model = PeftModel.from_pretrained(
            state["base_model"], args.adapters_root / adapter_id
        )
        peft_model.eval()
        backend = LocalQwenTargetBackend(
            peft_model, tokenizer, dirs_map, max_new_tokens=args.max_new_tokens
        )
        state["active_id"] = adapter_id
        state["peft_model"] = peft_model
        state["backend"] = backend
        return backend

    server = TargetServer(
        (args.host, args.port), AdapterRegistry(loader_fn=_load_adapter)
    )
    print(f"Serving G0 target adapters on http://{args.host}:{args.port} (loopback only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
