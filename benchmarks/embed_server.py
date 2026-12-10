"""A local embedding model behind an OpenAI-compatible ``/v1/embeddings`` endpoint, for runs without a paid API.

    pip install fastembed          # optional: the rest of the harness needs only the standard library
    python -m benchmarks.embed_server --model BAAI/bge-small-en-v1.5 --port 8089

Then point Neuronium at it with ``{"embeddings": {"provider": "openai", "name": "bge-small",
"base_url": "http://127.0.0.1:8089/v1"}}``. The model's weights are downloaded once by fastembed (ONNX, run on the
CPU). Every text is embedded the same way: Neuronium does not mark a query apart from a passage, so neither does
this server.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def serve(model: str, port: int, *, host: str = "127.0.0.1") -> None:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:  # pragma: no cover - an optional tool
        raise SystemExit("this tool needs fastembed: pip install fastembed") from exc
    embedder = TextEmbedding(model_name=model)
    lock = threading.Lock()  # one model, one batch at a time: the runtime already uses every core

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the http.server name
            if self.path.rstrip("/") not in ("/v1/embeddings", "/embeddings"):
                self.send_error(404)
                return
            body: dict[str, Any] = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            texts = body.get("input") or []
            texts = [texts] if isinstance(texts, str) else [str(t) for t in texts]
            with lock:
                vectors = [v.tolist() for v in embedder.embed(texts, batch_size=64)]
            data = json.dumps({"object": "list", "model": body.get("model") or model,
                               "data": [{"object": "embedding", "index": i, "embedding": v}
                                        for i, v in enumerate(vectors)]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    print(f"serving {model} on http://{host}:{port}/v1", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m benchmarks.embed_server", description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args(argv)
    serve(args.model, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
