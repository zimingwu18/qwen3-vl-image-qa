"""Replay one archived response pair through the production SSE client and router."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from evidence_vl.core import write_json
from evidence_vl.infer import Client, predict


def replay(trace):
    responses = iter(trace["calls"])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = next(responses, None)
            if self.path != "/v1/chat/completions" or not request.get("stream") or response is None:
                self.send_error(400)
                return
            event = {"choices": [{"delta": {"content": response["text"]}, "finish_reason": "stop"}],
                     "usage": response["usage"]}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            client = Client(f"http://127.0.0.1:{server.server_port}/v1", "trace-replay", timeout=10)
            canvas = Image.new("RGB", tuple(trace["original_size"]), "#e5ecea")
            fixture = {"question": "Replay routing on a blank canvas.", "choices": dict(zip("ABCD", "ABCD"))}
            actual = predict(client, canvas, fixture, trace["strategy"])
        finally:
            server.shutdown()
            worker.join()

    for key in ("box", "crop", "routing_reason", "answer"):
        if actual[key] != trace[key]:
            raise ValueError(f"Replay mismatch for {key}: {actual[key]} vs {trace[key]}")
    for key in ("stage", "image_size", "text", "usage"):
        if [c[key] for c in actual["calls"]] != [c[key] for c in trace["calls"]]:
            raise ValueError(f"Replay call mismatch for {key}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/replay.json"))
    args = parser.parse_args()
    trace = json.loads(Path(__file__).with_name("trace.json").read_text(encoding="utf-8"))
    actual = replay(trace)
    write_json(args.out, {"source_trace": trace, "local_replay": actual})
    print(f'Replay OK: answer={actual["answer"]}, crop={str(actual["crop"]).lower()}, '
          f'route={actual["routing_reason"]}, calls={len(actual["calls"])}')
    print(f"Saved {args.out.as_posix()}")


if __name__ == "__main__":
    main()
