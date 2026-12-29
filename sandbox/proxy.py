"""The only network endpoint an agent container can reach.

Selects the LoRA from the model name, caps model calls per rollout and records every exchange.
llama-server only returns exact token ids with tools when not streaming, so the proxy asks for a complete
answer, records its tokens for training and replays it to Pi as a stream.
"""
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("UPSTREAM", "http://host.docker.internal:8090")
MAX_CALLS = int(os.environ.get("MAX_CALLS", "12"))
# LoRA 0 is the existing harness-hub adapter, LoRA 1 is ours.
LORA_SCALE = {"base": (0.0, 0.0), "adapter": (1.0, 0.0), "ours": (0.0, 1.0)}
calls, lock = {}, threading.Lock()


class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def fail(self, status, message):
        body = json.dumps({"error": {"message": message, "type": "invalid_request_error"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        run = self.headers.get("Authorization", "").removeprefix("Bearer ")
        if self.path != "/v1/chat/completions" or body.get("model") not in LORA_SCALE:
            return self.fail(404, "unknown path or model")
        with lock:
            calls[run] = calls.get(run, 0) + 1
            n = calls[run]
        if n > MAX_CALLS:
            return self.fail(400, "call budget exhausted")
        body["lora"] = [{"id": i, "scale": scale} for i, scale in enumerate(LORA_SCALE[body["model"]])]
        body.update(stream=False, logprobs=True, return_tokens=True, verbose=True)
        body.pop("stream_options", None)
        request = urllib.request.Request(UPSTREAM + self.path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        record = {"run": run, "call": n, "model": body["model"]}
        try:
            with urllib.request.urlopen(request, timeout=400) as upstream:
                answer = json.load(upstream)
            verbose, choice = answer.pop("__verbose"), answer["choices"][0]
            record.update(prompt=verbose["prompt"], tokens=verbose["tokens"], finish=choice["finish_reason"],
                          logprobs=[t["logprob"] for t in choice["logprobs"]["content"]], message=choice["message"])
            self.replay(answer)
        except urllib.error.HTTPError as e:
            record["error"] = e.read().decode()
            self.fail(e.code, record["error"])
        except OSError as e:
            record["error"] = repr(e)
            self.fail(502, record["error"])
        with lock, open("/tmp/calls.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def replay(self, answer):
        choice = answer["choices"][0]
        delta = {k: v for k, v in choice["message"].items() if v}
        for i, call in enumerate(delta.get("tool_calls", [])):
            call["index"] = i
        common = {"id": answer["id"], "object": "chat.completion.chunk", "created": answer["created"], "model": answer["model"]}
        chunks = [
            common | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            common | {"choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
            common | {"choices": [], "usage": answer["usage"]},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write("".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n")


ThreadingHTTPServer(("0.0.0.0", 8000), Proxy).serve_forever()
