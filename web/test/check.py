#!/usr/bin/env python3
"""Run random queries in a browser, on the CPU and the GPU, and compare the rows.

Needs a build of the page (web/build.sh) and Chrome. Without a GPU, as in CI,
--software makes Chrome compute WebGPU on the CPU.
"""
import argparse
import functools
import http.server
import json
import pathlib
import queue
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = pathlib.Path(__file__).resolve().parent
DIST = HERE.parent / "dist"
CHROMES = [
    "google-chrome",
    "chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, outcomes, **kwargs):
        self.outcomes = outcomes
        super().__init__(*args, directory=DIST, **kwargs)

    def translate_path(self, path):
        name = path.split("?")[0].lstrip("/")
        if name in ("api.js", "check.html", "queries.js"):
            return str(HERE / name)
        return super().translate_path(path)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(204)
        self.end_headers()
        self.outcomes.put(json.loads(body))

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=int, default=300, help="stop after this time")
    parser.add_argument("--chrome", help="the program to start")
    parser.add_argument("--software", action="store_true", help="WebGPU without a GPU")
    parser.add_argument("--console", action="store_true", help="show Chrome's messages")
    options = parser.parse_args()
    chrome = options.chrome or next(filter(None, map(shutil.which, CHROMES)), None)
    if chrome is None:
        sys.exit("no Chrome found; name it with --chrome")

    outcomes = queue.Queue()
    handler = functools.partial(Handler, outcomes=outcomes)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    query = "&".join(f"{k}={getattr(options, k)}" for k in ("queries", "rows", "seed", "seconds"))
    url = f"http://localhost:{server.server_port}/check.html?{query}"
    flags = ["--headless=new", "--no-first-run", "--disable-extensions"]
    if options.software:
        flags += ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"]
        flags += ["--enable-features=Vulkan", "--use-vulkan=swiftshader"]
    if options.console:
        flags.append("--enable-logging=stderr")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = subprocess.Popen(
            [chrome, *flags, f"--user-data-dir={profile}", url],
            stdout=subprocess.DEVNULL,
            stderr=None if options.console else subprocess.DEVNULL,
        )
        try:
            outcome = outcomes.get(timeout=options.seconds + 120)
        except queue.Empty:
            outcome = {"error": "the page did not answer"}
        finally:
            browser.terminate()
            browser.wait()
    print(json.dumps(outcome, indent=1, ensure_ascii=False))
    failed = "error" in outcome or outcome["differ"] or outcome["failed"]
    sys.exit(1 if failed or not outcome["onGpu"] else 0)


main()
