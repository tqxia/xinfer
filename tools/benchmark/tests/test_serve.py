"""CPU unit tests for the concurrent HTTP/SSE serving benchmark harness."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.benchmark import cli as benchmark_cli
from tools.benchmark import serve as serve_bench


class _MockServerState:
    def __init__(self):
        self.lock = threading.Lock()
        self.metrics = dict(
            active_slots=0,
            queued_requests=0,
            requests_completed=0,
            prefill_tokens_total=0,
            completion_tokens_total=0,
            prefill_steps_total=0,
            prefill_us_total=0,
            decode_steps_total=0,
            decode_us_total=0,
            decode_active_rows_total=0,
            decode_span_rows_total=0,
        )


def _start_mock_server():
    state = _MockServerState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            if self.path == "/ready":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/metrics":
                with state.lock:
                    payload = json.dumps(state.metrics).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt_tokens = len(req["prompt"].split())
            max_tokens = int(req.get("max_tokens", 1))
            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))

            with state.lock:
                state.metrics["requests_completed"] += 1
                state.metrics["prefill_steps_total"] += 1
                state.metrics["prefill_tokens_total"] += prompt_tokens
                state.metrics["prefill_us_total"] += 2200
                decode_steps = max(max_tokens - 1, 0)
                state.metrics["decode_steps_total"] += decode_steps
                state.metrics["decode_us_total"] += decode_steps * 1100
                state.metrics["decode_active_rows_total"] += decode_steps
                state.metrics["decode_span_rows_total"] += decode_steps
                state.metrics["completion_tokens_total"] += max_tokens

            usage = dict(
                prompt_tokens=prompt_tokens,
                completion_tokens=max_tokens,
                total_tokens=prompt_tokens + max_tokens,
            )
            if not stream:
                body = json.dumps(dict(id="cmpl-1", choices=[], usage=usage)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for idx in range(max_tokens):
                chunk = dict(choices=[dict(index=0, text=f"t{idx} ", finish_reason=None)])
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.001)
            finish_chunk = dict(choices=[dict(index=0, text="", finish_reason="length")])
            self.wfile.write(f"data: {json.dumps(finish_chunk)}\n\n".encode("utf-8"))
            if include_usage:
                self.wfile.write(
                    f"data: {json.dumps(dict(choices=[], usage=usage))}\n\n".encode("utf-8")
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1], state


class ServeBenchmarkTests(unittest.TestCase):
    def test_calibrate_stream_and_concurrency_level(self):
        server, port, _ = _start_mock_server()
        try:
            args = SimpleNamespace(waves=2, output_tokens=[3, 5])
            prompt, actual = serve_bench.calibrate_prompt("127.0.0.1", port, 12)
            self.assertEqual(actual, 12)
            level = serve_bench.run_concurrency_level("127.0.0.1", port, 2, prompt, actual, args)
            self.assertEqual(level["concurrency"], 2)
            self.assertEqual(level["requests"], 4)
            # Waves=2, concurrency=2, output_tokens=[3, 5] -> 16 completion tokens total.
            self.assertEqual(level["completion_tokens_total"], 16)
            self.assertEqual(level["prompt_tokens_total"], 48)
            self.assertGreater(level["output_tokens_per_second"], 0.0)
            self.assertGreater(level["ttft_ms"]["median"], 0.0)
            self.assertGreater(level["tpot_ms"]["median"], 0.0)
            self.assertIn("itl_ms", level)
            em = level["engine_metrics"]
            self.assertEqual(em["requests_completed"], 4)
            self.assertEqual(em["prefill_steps"], 4)
            self.assertEqual(em["decode_steps"], 12)
            self.assertAlmostEqual(em["decode_hole_fraction"], 0.0)
            self.assertGreater(em["mean_decode_step_ms"], 0.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_metrics_delta_step_and_hole_fractions(self):
        before = dict(
            active_slots=0,
            queued_requests=0,
            requests_completed=1,
            prefill_tokens_total=100,
            completion_tokens_total=10,
            prefill_steps_total=1,
            prefill_us_total=5000,
            decode_steps_total=10,
            decode_us_total=10000,
            decode_active_rows_total=10,
            decode_span_rows_total=10,
        )
        after = dict(
            active_slots=0,
            queued_requests=0,
            requests_completed=5,
            prefill_tokens_total=500,
            completion_tokens_total=50,
            prefill_steps_total=5,
            prefill_us_total=25000,
            decode_steps_total=30,
            decode_us_total=50000,
            decode_active_rows_total=70,
            decode_span_rows_total=90,
        )
        delta = serve_bench.metrics_delta(before, after)
        self.assertEqual(delta["requests_completed"], 4)
        self.assertEqual(delta["decode_steps"], 20)
        self.assertEqual(delta["decode_active_rows"], 60)
        self.assertEqual(delta["decode_span_rows"], 80)
        self.assertEqual(delta["decode_hole_rows"], 20)
        self.assertAlmostEqual(delta["mean_decode_batch"], 3.0)
        self.assertAlmostEqual(delta["mean_decode_span"], 4.0)
        self.assertAlmostEqual(delta["decode_hole_fraction"], 0.25)
        self.assertAlmostEqual(delta["mean_prefill_step_ms"], 5.0)
        self.assertAlmostEqual(delta["mean_decode_step_ms"], 2.0)

    def test_parse_gpu_telemetry_and_minimal_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "gpu.csv"
            csv_path.write_text(
                "timestamp, utilization.gpu [%], utilization.memory [%], "
                "memory.used [MiB], power.draw [W]\n"
                "2026/01/01 00:00:00.000, 40 %, 30 %, 2048 MiB, 110.5 W\n"
                "2026/01/01 00:00:01.000, 80 %, 60 %, 4096 MiB, 180.0 W\n"
            )
            stats = serve_bench.parse_gpu_telemetry(csv_path)
            self.assertEqual(stats["samples"], 2)
            self.assertEqual(stats["peak_memory_used_mib"], 4096.0)
            self.assertEqual(stats["mean_gpu_util_percent"], 60.0)
            self.assertEqual(stats["max_power_draw_w"], 180.0)

        args = benchmark_cli.build_parser().parse_args(
            [
                "serve",
                "--packages",
                "artifacts/qwen35/0.8b/text-bundled",
                "--output",
                "out",
                "--concurrencies",
                "1",
                "4",
                "8",
                "--output-tokens",
                "32",
                "64",
            ]
        )
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.concurrencies, [1, 4, 8])
        self.assertEqual(args.output_tokens, [32, 64])

        for removed in (
            ("--endpoint", "chat"),
            ("--max-batch-size", "4"),
            ("--max-queued-requests", "64"),
            ("--temperature", "0.7"),
            ("--top-p", "0.9"),
            ("--top-k", "40"),
            ("--seed", "1"),
            ("--startup-timeout", "60"),
            ("--request-timeout", "60"),
        ):
            with self.subTest(option=removed[0]), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as stopped:
                    benchmark_cli.build_parser().parse_args(
                        ["serve", "--packages", "pkg", "--output", "out", *removed]
                    )
                self.assertEqual(stopped.exception.code, 2)

    def test_occupied_or_dangling_symlink_output_is_rejected_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            dangling = Path(tmp) / "dangling"
            dangling.symlink_to(Path(tmp) / "nonexistent")
            args = benchmark_cli.build_parser().parse_args(
                ["serve", "--packages", tmp, "--output", str(dangling)]
            )
            with patch.object(serve_bench, "resolve_gpu") as resolve:
                with self.assertRaisesRegex(ValueError, "Choose an absent output directory"):
                    serve_bench.run_serve_benchmark(args)
            resolve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
