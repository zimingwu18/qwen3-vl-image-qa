import base64
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from evidence_vl.core import coordinate_token_positions, evidence, normalize_box, open_image, pixel_box, read_jsonl
from evidence_vl.data import prepare_hrbench, prepare_viscot, save_rows
from evidence_vl.infer import Client, predict


class PipelineTest(unittest.TestCase):
    def test_synchronous_generation_leaves_ttft_unmeasured(self):
        class SynchronousClient:
            def generate(self, *_args):
                return {"text": "red", "start_to_first_ms": None}

        result = predict(SynchronousClient(), Image.new("RGB", (8, 8)),
                         {"question": "What color is the square?"}, "low")
        self.assertEqual(result["answer"], "red")
        self.assertIsNone(result["first_stage_ttft_ms"])
        self.assertIsNone(result["final_stage_ttft_ms"])

    def test_coordinate_mask_keeps_digits_in_answer_and_prefix_unsupervised_by_box(self):
        prefix = "用户问 45\n"
        target = '{"box":[1,22,345,999],"answer":"123 apples"}'
        text = prefix + target
        offsets = [(i, i+1) for i in range(len(text))]
        indices = coordinate_token_positions(target, len(prefix), offsets)
        self.assertEqual("".join(text[i] for i in indices), "122345999")
        self.assertTrue(all(i < text.index('"answer"') for i in indices))

    def test_hrbench_cycle_zero_subset(self):
        png = io.BytesIO()
        Image.new("RGB", (640, 480), "red").save(png, "PNG")
        encoded = base64.b64encode(png.getvalue()).decode()
        rows = [
            {"index": n, "cycle_category": cycle, "category": category, "image": encoded,
             "question": "What color?", "A": "red", "B": "blue", "C": "green", "D": "white", "answer": "A"}
            for n, (cycle, category) in enumerate([("0", "single"), ("0", "cross"), ("1", "single")])
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parquet = root / "fixture.parquet"
            pq.write_table(pa.Table.from_pylist(rows), parquet)
            prepare_hrbench(root, 2, 17, parquet)
            selected = read_jsonl(root / "eval.jsonl")
            self.assertEqual({row["id"] for row in selected}, {"0", "1"})
            self.assertEqual(len({row["image_id"] for row in selected}), 1)
            self.assertEqual(open_image(root / selected[0]["image"]).size, (640, 480))

    def test_viscot_disjoint_and_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename, color in (("red.jpg", "red"), ("blue.jpg", "blue")):
                Image.new("RGB", (1000, 500), color).save(root / filename)
            annotations = root / "raw.jsonl"
            save_rows(annotations, [
                {"image": filename, "width": 500, "height": 250,
                 "question": question, "answer": "color", "bboxs": [[50, 50, 100, 100], [90, 50, 105, 100]]}
                for filename in ("red.jpg", "blue.jpg") for question in ("What color?", "Which color?")
            ])
            prepare_viscot(root, root, annotations, 2, 17)
            train, val = (read_jsonl(root / f"{split}.jsonl") for split in ("train", "val"))
            self.assertEqual((len(train), len(val)), (2, 2))
            self.assertTrue({r["image_id"] for r in train}.isdisjoint(r["image_id"] for r in val))
            self.assertEqual(train[0]["box"], [100, 200, 210, 400])
            self.assertEqual(pixel_box(normalize_box([50, 50, 105, 100], 500, 250), (1000, 500)),
                             (100, 100, 210, 200))

    def test_viscot_holdout_excludes_original_names_and_duplicate_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, color in (("old.jpg", "red"), ("copy.jpg", "blue"),
                                ("new.jpg", "green"), ("next.jpg", "black")):
                Image.new("RGB", (100, 100), color).save(root / name)
            from evidence_vl.core import sha256

            excluded = root / "prior.jsonl"
            save_rows(excluded, [
                {"image": "old.jpg", "image_id": "different encoding"},
                {"image": "earlier-name.jpg", "image_id": sha256((root / "copy.jpg").read_bytes())},
            ])
            annotations = root / "raw.jsonl"
            save_rows(annotations, [
                {"image": image.name, "width": 100, "height": 100, "question": question,
                 "answer": "color", "bboxs": [[10, 10, 50, 50]]}
                for image in sorted(root.glob("*.jpg")) for question in ("A?", "B?", "C?")
            ])
            prepare_viscot(root, root, annotations, 2, 17, (excluded,), cache_images=1)
            selected = read_jsonl(root / "val.jsonl")
            self.assertEqual({Path(row["image"]).name for row in selected}, {"new.jpg", "next.jpg"})
            self.assertFalse((root / "train.jsonl").exists())
            prime = read_jsonl(root / "cache-prime.jsonl")
            measured = read_jsonl(root / "cache-measure.jsonl")
            self.assertEqual(len({row["question"] for row in prime + measured}), 3)
            self.assertEqual(len({row["image_id"] for row in prime + measured}), 1)
            self.assertNotEqual(read_jsonl(root / "cache-calibration.jsonl")[0]["image_id"], prime[0]["image_id"])

    def test_streaming_two_stage_path(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(payload)
                content = '{"box":[200,200,300,300],"answer":"B"}' if len(requests) == 1 else "A"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in [
                    {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"completion_tokens": 4}},
                ]:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                client = Client(f"http://127.0.0.1:{server.server_port}/v1", "fixture")
                result = predict(client, Image.new("RGB", (1000, 1000)), {
                    "question": "What color?", "choices": dict(zip("ABCD", ("red", "blue", "green", "white"))),
                }, "adaptive")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result["answer"], "A")
        self.assertTrue(result["crop"])
        self.assertEqual([call["stage"] for call in result["calls"]], ["locate", "crop_answer"])
        self.assertEqual(result["calls"][1]["image_size"], [130, 130])
        self.assertEqual(result["calls"][1]["usage"]["completion_tokens"], 4)
        self.assertLess(result["first_stage_ttft_ms"], result["final_stage_ttft_ms"])
        self.assertLessEqual(result["final_stage_ttft_ms"], result["e2e_ms"])
        self.assertEqual(evidence('{"box":[true,0,100,100],"answer":"A"}'), (None, "A"))


if __name__ == "__main__":
    unittest.main()
