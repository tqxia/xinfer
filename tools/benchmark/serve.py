"""Concurrent HTTP/SSE serving benchmark for native xinfer_serve."""

from concurrent.futures import ThreadPoolExecutor
import csv
import http.client
import json
import os
import platform
import socket
import subprocess
import threading
import time

from compiler.common.artifacts import default_build_dir, require, sha256, write_json
from compiler.common.metadata import read_package_metadata
from tools.benchmark.common import distribution, resolve_gpu, wait_idle, worker_environment
from tools.packages import validate_model_metadata, validate_shared_weights

COMPLETIONS_PATH = "/v1/completions"
STARTUP_TIMEOUT_S = 180.0
REQUEST_TIMEOUT_S = 300.0
DEFAULT_QUEUE_LIMIT = 64

PROMPT_WORDS = (
    "apple",
    "river",
    "cloud",
    "stone",
    "music",
    "light",
    "ocean",
    "spark",
    "trail",
    "cedar",
    "amber",
    "brook",
    "coral",
    "delta",
    "ember",
    "frost",
)


def _linked_sonames(ldd_output):
    sonames = []
    for line in ldd_output.splitlines():
        parts = line.strip().split()
        if parts:
            sonames.append(parts[0])
    return sonames


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _http_json(host, port, method, path, payload=None, timeout=30.0):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def wait_ready(host, port, proc, timeout_s=STARTUP_TIMEOUT_S):
    start = time.perf_counter()
    deadline = start + timeout_s
    while time.perf_counter() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"xinfer_serve exited early with code {code}")
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            try:
                conn.request("GET", "/ready")
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return (time.perf_counter() - start) * 1000.0
            finally:
                conn.close()
        except OSError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"xinfer_serve did not become ready within {timeout_s}s")


def get_metrics(host, port, timeout=10.0):
    status, data = _http_json(host, port, "GET", "/metrics", timeout=timeout)
    require(status == 200 and isinstance(data, dict), f"GET /metrics failed with HTTP {status}")
    return data


def _prompt_text(word_count):
    return " ".join(PROMPT_WORDS[i % len(PROMPT_WORDS)] for i in range(word_count))


def _request_payload(prompt, output_tokens, *, stream, include_usage):
    payload = dict(
        prompt=prompt,
        max_tokens=output_tokens,
        temperature=0.0,
        ignore_eos=True,
        stream=stream,
    )
    if stream and include_usage:
        payload["stream_options"] = {"include_usage": True}
    return payload


def calibrate_prompt(host, port, target_tokens, timeout=REQUEST_TIMEOUT_S):
    """Find deterministic prompt text whose server-tokenized length matches target_tokens."""
    cache = {}

    def measure(word_count):
        if word_count not in cache:
            payload = _request_payload(
                _prompt_text(word_count), 1, stream=False, include_usage=False
            )
            status, body = _http_json(
                host, port, "POST", COMPLETIONS_PATH, payload, timeout=timeout
            )
            require(
                status == 200 and isinstance(body, dict) and "usage" in body,
                f"Prompt calibration request failed with HTTP {status}: {body}",
            )
            cache[word_count] = int(body["usage"]["prompt_tokens"])
        return cache[word_count]

    low_n = 1
    low_tok = measure(low_n)
    require(
        low_tok <= target_tokens,
        f"Minimum prompt ({low_tok} tokens) exceeds requested --prompt-tokens {target_tokens}",
    )
    if low_tok == target_tokens:
        return _prompt_text(low_n), low_tok

    guess = max(1, target_tokens - (low_tok - 1))
    guess_tok = measure(guess)
    if guess_tok == target_tokens:
        return _prompt_text(guess), guess_tok

    if guess_tok < target_tokens:
        lo, hi = guess, guess
        while measure(hi) < target_tokens:
            lo = hi
            hi = min(hi * 2, target_tokens * 4)
            if hi == lo:
                break
    else:
        lo, hi = low_n, guess

    best_n, best_tok = low_n, low_tok
    while lo <= hi:
        mid = (lo + hi) // 2
        tok = measure(mid)
        if tok == target_tokens:
            return _prompt_text(mid), tok
        if tok < target_tokens:
            if tok > best_tok:
                best_n, best_tok = mid, tok
            lo = mid + 1
        else:
            hi = mid - 1
    return _prompt_text(best_n), best_tok


def stream_request(host, port, prompt, output_tokens, timeout=REQUEST_TIMEOUT_S):
    """Send one streaming SSE request and measure TTFT, TPOT, ITL, E2E and token counts."""
    payload = _request_payload(prompt, output_tokens, stream=True, include_usage=True)
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_start = time.perf_counter()
    first_token_t = None
    last_token_t = None
    itls_ms = []
    chunks_with_text = 0
    output_chars = 0
    usage = None
    saw_done = False

    try:
        conn.request(
            "POST", COMPLETIONS_PATH, body=body, headers={"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"POST {COMPLETIONS_PATH} failed with HTTP {resp.status}: {err_body}"
            )

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].lstrip()
            if data == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(f"SSE stream error: {chunk['error']}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta_text = choices[0].get("text") or ""
                if delta_text:
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    else:
                        itls_ms.append((now - last_token_t) * 1000.0)
                    last_token_t = now
                    chunks_with_text += 1
                    output_chars += len(delta_text)
    finally:
        conn.close()

    t_end = time.perf_counter()
    require(saw_done, "SSE stream terminated without data: [DONE]")
    require(
        isinstance(usage, dict) and "completion_tokens" in usage and "prompt_tokens" in usage,
        "SSE stream did not return a usage chunk",
    )
    completion_tokens = int(usage["completion_tokens"])
    prompt_tokens = int(usage["prompt_tokens"])
    require(
        completion_tokens == output_tokens,
        f"Expected {output_tokens} completion tokens, got {completion_tokens}",
    )
    if first_token_t is None:
        first_token_t = t_end
    ttft_ms = (first_token_t - t_start) * 1000.0
    e2e_ms = (t_end - t_start) * 1000.0
    tpot_ms = (
        (t_end - first_token_t) * 1000.0 / (completion_tokens - 1) if completion_tokens > 1 else 0.0
    )
    return dict(
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_ms=e2e_ms,
        itls_ms=itls_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        chunks_with_text=chunks_with_text,
        output_chars=output_chars,
    )


def metrics_delta(before, after):
    """Compute step, timing, and slot-hole deltas between two /metrics snapshots."""

    def diff(key):
        return int(after[key]) - int(before[key])

    prefill_steps = diff("prefill_steps_total")
    prefill_tokens = diff("prefill_tokens_total")
    prefill_ms = diff("prefill_us_total") / 1000.0
    decode_steps = diff("decode_steps_total")
    decode_ms = diff("decode_us_total") / 1000.0
    decode_active_rows = diff("decode_active_rows_total")
    decode_span_rows = diff("decode_span_rows_total")
    decode_hole_rows = max(decode_span_rows - decode_active_rows, 0)

    return dict(
        requests_completed=diff("requests_completed"),
        completion_tokens=diff("completion_tokens_total"),
        prefill_steps=prefill_steps,
        prefill_tokens=prefill_tokens,
        prefill_ms=prefill_ms,
        mean_prefill_step_ms=prefill_ms / prefill_steps if prefill_steps else 0.0,
        decode_steps=decode_steps,
        decode_ms=decode_ms,
        mean_decode_step_ms=decode_ms / decode_steps if decode_steps else 0.0,
        decode_active_rows=decode_active_rows,
        decode_span_rows=decode_span_rows,
        decode_hole_rows=decode_hole_rows,
        mean_decode_batch=decode_active_rows / decode_steps if decode_steps else 0.0,
        mean_decode_span=decode_span_rows / decode_steps if decode_steps else 0.0,
        decode_hole_fraction=decode_hole_rows / decode_span_rows if decode_span_rows else 0.0,
    )


def summarize_level(concurrency, wall_s, results, engine_delta):
    require(bool(results), "No completed requests for concurrency level")
    require(wall_s > 0, "Wall time must be positive")
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_completion = sum(r["completion_tokens"] for r in results)
    all_itls = [itl for r in results for itl in r["itls_ms"]]
    level = dict(
        concurrency=concurrency,
        requests=len(results),
        wall_s=wall_s,
        prompt_tokens_total=total_prompt,
        completion_tokens_total=total_completion,
        output_tokens_per_second=total_completion / wall_s,
        total_tokens_per_second=(total_prompt + total_completion) / wall_s,
        requests_per_second=len(results) / wall_s,
        ttft_ms=distribution([r["ttft_ms"] for r in results]),
        tpot_ms=distribution([r["tpot_ms"] for r in results]),
        e2e_ms=distribution([r["e2e_ms"] for r in results]),
        engine_metrics=engine_delta,
    )
    if all_itls:
        level["itl_ms"] = distribution(all_itls)
    return level


def run_concurrency_level(host, port, concurrency, prompt, expected_prompt_tokens, args):
    barrier = threading.Barrier(concurrency)
    output_schedule = args.output_tokens
    waves = args.waves
    wall_start = None
    start_lock = threading.Lock()

    def worker(worker_idx):
        nonlocal wall_start
        barrier.wait()
        with start_lock:
            if wall_start is None:
                wall_start = time.perf_counter()
        out = []
        for wave in range(waves):
            req_idx = wave * concurrency + worker_idx
            target_out = output_schedule[req_idx % len(output_schedule)]
            result = stream_request(host, port, prompt, target_out)
            require(
                result["prompt_tokens"] == expected_prompt_tokens,
                f"Prompt tokens differed: expected {expected_prompt_tokens}, "
                f"got {result['prompt_tokens']}",
            )
            out.append(result)
        return out

    before = get_metrics(host, port)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, idx) for idx in range(concurrency)]
        results = [item for fut in futures for item in fut.result()]
    wall_s = time.perf_counter() - wall_start
    after = get_metrics(host, port)
    return summarize_level(concurrency, wall_s, results, metrics_delta(before, after))


def parse_gpu_telemetry(csv_path):
    """Parse nvidia-smi CSV telemetry into peak memory and utilization summaries."""
    if not csv_path.is_file():
        return {}
    gpu_utils, mem_utils, mem_mib, power_w = [], [], [], []
    with csv_path.open() as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                gpu_utils.append(float(row[1].strip().rstrip("%").strip()))
                mem_utils.append(float(row[2].strip().rstrip("%").strip()))
                mem_mib.append(float(row[3].strip().split()[0]))
                power_str = row[4].strip().split()[0]
                if power_str != "[N/A]":
                    power_w.append(float(power_str))
            except ValueError:
                continue
    if not mem_mib:
        return {}
    out = dict(
        samples=len(mem_mib),
        peak_memory_used_mib=max(mem_mib),
        mean_gpu_util_percent=sum(gpu_utils) / len(gpu_utils),
        max_gpu_util_percent=max(gpu_utils),
        mean_mem_util_percent=sum(mem_utils) / len(mem_utils),
    )
    if power_w:
        out["max_power_draw_w"] = max(power_w)
    return out


def package_max_batch_size(metadata):
    state = metadata.get("state") or []
    require(bool(state) and bool(state[0].get("shape")), "Package metadata missing state shape")
    batch = int(state[0]["shape"][0])
    require(batch >= 1, f"Invalid package batch capacity: {batch}")
    return batch


def validate_serve_options(args, metadata):
    validate_model_metadata(metadata)
    require("tokenizer" in metadata, "Serving benchmark requires a tokenizer-bundled package")
    require(args.prompt_tokens >= 1, "prompt_tokens must be positive")
    require(
        bool(args.output_tokens) and all(v >= 1 for v in args.output_tokens),
        "output_tokens must be positive",
    )
    require(
        bool(args.concurrencies) and all(c >= 1 for c in args.concurrencies),
        "concurrencies must be positive",
    )
    require(
        len(set(args.concurrencies)) == len(args.concurrencies),
        "concurrencies must be distinct",
    )
    require(args.waves >= 1 and args.warmup >= 0, "waves must be >= 1 and warmup >= 0")
    max_batch = package_max_batch_size(metadata)
    require(
        args.prompt_tokens + max(args.output_tokens) <= metadata["cache_length"],
        "prompt_tokens + max(output_tokens) exceeds bundle cache_length",
    )
    return max_batch


def capture_serve_environment(args, out, gpu, binary, package_dir, metadata, max_batch):
    linked = subprocess.check_output(
        ["ldd", str(binary)], env=worker_environment(gpu, native=True), text=True
    )
    sonames = _linked_sonames(linked)
    require(
        not any(name.startswith(("libpython", "libtorch_python")) for name in sonames),
        "Native server links Python",
    )
    (out / "server.ldd").write_text(linked)
    entries = {}
    for kind, declared in metadata["entries"].items():
        package = package_dir / f"{kind}.pt2"
        size, digest = package.stat().st_size, sha256(package)
        require(
            declared["bytes"] == size and declared["sha256"] == digest,
            f"Package file differs from metadata: {kind}",
        )
        entries[kind] = dict(bytes=size, sha256=digest)
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm,clocks.max.memory",
            "--format=csv",
        ],
        text=True,
    )
    return dict(
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        affinity=sorted(os.sched_getaffinity(0)),
        binary=str(binary),
        binary_sha256=sha256(binary),
        allow_busy=args.allow_busy,
        gpu_uuid=gpu,
        gpu=gpu_info,
        max_batch_size=max_batch,
        package=dict(metadata=metadata, entries=entries),
        shared_weights=validate_shared_weights(package_dir, metadata),
    )


def print_serve_summary(summary):
    print(
        f"serve model={summary['model_type']} max_batch={summary['max_batch_size']} "
        f"prompt={summary['prompt_tokens_actual']} output={summary['output_tokens']} "
        f"status={summary['status']}",
        flush=True,
    )
    for row in summary["levels"]:
        m = row["engine_metrics"]
        print(
            f"  B={row['concurrency']:<2d} "
            f"out_tok/s={row['output_tokens_per_second']:7.1f} "
            f"ttft_p50={row['ttft_ms']['median']:6.1f}ms "
            f"tpot_p50={row['tpot_ms']['median']:5.2f}ms "
            f"e2e_p50={row['e2e_ms']['median']:6.1f}ms "
            f"dec_step={m['mean_decode_step_ms']:5.2f}ms "
            f"mean_b={m['mean_decode_batch']:4.2f} "
            f"holes={m['decode_hole_fraction'] * 100:4.1f}%",
            flush=True,
        )


def run_serve_benchmark(args):
    require(
        not args.output.exists() and not args.output.is_symlink(),
        "Choose an absent output directory",
    )
    package_dir = args.packages.resolve()
    metadata = read_package_metadata(package_dir)
    max_batch = validate_serve_options(args, metadata)
    binary = (args.native or default_build_dir() / "xinfer_serve").resolve()
    require(binary.is_file(), "Build xinfer_serve with -DXINFER_BUILD_SERVER=ON first")

    gpu = resolve_gpu(args.gpu)
    out = args.output.resolve()
    out.mkdir(parents=True)

    proc = None
    monitor = None
    try:
        env_info = capture_serve_environment(
            args, out, gpu, binary, package_dir, metadata, max_batch
        )
        write_json(out / "environment.json", env_info)
        wait_idle(gpu, args.allow_busy, out / "before-idle.json")

        port = _free_port()
        host = "127.0.0.1"
        cmd = [str(binary), str(package_dir), "--host", host, "--port", str(port)]
        if max(args.concurrencies) > DEFAULT_QUEUE_LIMIT:
            cmd.extend(["--max-queued-requests", str(max(args.concurrencies) * 2)])

        telemetry_path = out / "gpu.csv"
        server_log = out / "server.log"
        with telemetry_path.open("w") as telemetry, server_log.open("w") as log:
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    gpu,
                    "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem",
                    "--format=csv",
                    "-l",
                    "1",
                ],
                stdout=telemetry,
                stderr=log,
            )
            proc = subprocess.Popen(
                cmd,
                env=worker_environment(gpu, native=True),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            startup_ms = wait_ready(host, port, proc)
            prompt, actual_prompt_tokens = calibrate_prompt(host, port, args.prompt_tokens)

            for _ in range(args.warmup):
                stream_request(host, port, prompt, args.output_tokens[0])

            levels = []
            for concurrency in args.concurrencies:
                level = run_concurrency_level(
                    host, port, concurrency, prompt, actual_prompt_tokens, args
                )
                levels.append(level)
                print(
                    f"concurrency={concurrency} out_tok/s={level['output_tokens_per_second']:.1f} "
                    f"ttft_p50={level['ttft_ms']['median']:.1f}ms "
                    f"tpot_p50={level['tpot_ms']['median']:.2f}ms",
                    flush=True,
                )

            final_metrics = get_metrics(host, port)
            proc.terminate()
            exit_code = proc.wait(timeout=15)
            proc = None
            require(exit_code == 0, f"xinfer_serve exited with status {exit_code}")

            monitor.terminate()
            monitor.wait(timeout=10)
            monitor = None

        wait_idle(gpu, args.allow_busy, out / "after-idle.json")
        summary = dict(
            model_type=metadata["model_type"],
            status="provisional_shared_gpu" if args.allow_busy else "idle_boundaries_checked",
            max_batch_size=max_batch,
            prompt_tokens_requested=args.prompt_tokens,
            prompt_tokens_actual=actual_prompt_tokens,
            output_tokens=list(args.output_tokens),
            waves=args.waves,
            warmup=args.warmup,
            startup_ms=startup_ms,
            gpu_telemetry=parse_gpu_telemetry(telemetry_path),
            levels=levels,
            final_engine_metrics=final_metrics,
        )
        write_json(out / "summary.json", summary)
        print_serve_summary(summary)
        return summary
    except Exception as error:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=5)
        write_json(out / "failure.json", dict(error=str(error)))
        raise
