from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8501


def is_streamlit_healthy(port: int, timeout: float = 1.0) -> bool:
    """Return True if a Streamlit server responds 200 ok on the given local port."""
    url = f"http://{DEFAULT_HOST}:{port}/_stcore/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="ignore").strip().lower()
            return response.status == 200 and "ok" in body
    except (OSError, urllib.error.URLError, TimeoutError):
        return False


def is_port_free(port: int) -> bool:
    """Return True if 127.0.0.1:port can be bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def find_available_port(start_port: int = DEFAULT_PORT, max_tries: int = 20) -> int:
    """Return the first bindable local port starting from start_port."""
    for port in range(start_port, start_port + max_tries):
        if is_port_free(port):
            return port
    raise RuntimeError(
        f"No free port found in range {start_port}-{start_port + max_tries - 1}."
    )


def build_streamlit_command(port: int) -> list[str]:
    """Build the command to start Streamlit bound to localhost."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        f"--server.address={DEFAULT_HOST}",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]


def ensure_first_run_streamlit_config() -> None:
    """Ensure Streamlit skips telemetry/onboarding prompts on first run."""
    if not os.environ.get("STREAMLIT_BROWSER_GATHER_USAGE_STATS"):
        os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"


def wait_for_server(proc: subprocess.Popen, port: int, timeout: float = 90.0) -> bool:
    """Wait until Streamlit responds healthy or the process exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        if is_streamlit_healthy(port):
            return True
        time.sleep(0.4)
    return False


def main(argv: list[str] | None = None) -> int:
    """Launch the Retail Store AI Assistant and open it in the browser."""
    parser = argparse.ArgumentParser(description="Launch Retail Store AI Assistant")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="Preferred local port"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without opening a browser tab",
    )
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)
    ensure_first_run_streamlit_config()

    if not APP_PATH.is_file():
        print(f"Error: Streamlit entrypoint not found at {APP_PATH}", file=sys.stderr)
        return 1

    # Reuse an already-running instance instead of spawning a duplicate server.
    if is_streamlit_healthy(args.port):
        app_url = f"http://{DEFAULT_HOST}:{args.port}"
        print(f"Retail Store AI Assistant is already running at {app_url}")
        if not args.no_browser:
            webbrowser.open(app_url)
        return 0

    port = find_available_port(args.port)
    app_url = f"http://{DEFAULT_HOST}:{port}"
    print("Starting Retail Store AI Assistant...")
    print("Loading catalog embeddings and RAG pipeline; please wait...")

    cmd = build_streamlit_command(port)
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdin=subprocess.DEVNULL)

    try:
        if not wait_for_server(proc, port):
            exit_code = proc.poll()
            if exit_code is not None:
                print(
                    f"\nStreamlit exited unexpectedly (code {exit_code}).",
                    file=sys.stderr,
                )
                return exit_code or 1
            print(
                f"\nTimed out waiting for Streamlit on {app_url}.",
                file=sys.stderr,
            )
            proc.terminate()
            return 1

        print(f"\nRetail Store AI Assistant is ready at {app_url}")
        print("Keep this window open while using the app. Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(app_url)

        return proc.wait()
    except KeyboardInterrupt:
        print("\nStopping Retail Store AI Assistant...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
