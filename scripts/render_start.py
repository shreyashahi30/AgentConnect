"""Start AgentConnect on Render, then seed demo data once the API is healthy."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import httpx


def main() -> None:
    port = os.environ.get("PORT", "10000")
    base_url = f"http://127.0.0.1:{port}"

    server = subprocess.Popen([
        sys.executable, "-m", "uvicorn", "backend.main:app",
        "--host", "0.0.0.0", "--port", port,
    ])

    def stop_server(_signum=None, _frame=None):
        if server.poll() is None:
            server.terminate()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)

    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Uvicorn exited early with code {server.returncode}")
            try:
                response = httpx.get(f"{base_url}/health", timeout=3)
                if response.is_success:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("AgentConnect API did not become healthy within 120 seconds")

        print("API is healthy; seeding demo data...", flush=True)
        seed_env = os.environ.copy()
        seed_env["API_BASE_URL"] = base_url
        subprocess.run([sys.executable, "-m", "scripts.seed_demo"], env=seed_env, check=True)
        print("Demo data seeding completed.", flush=True)

        exit_code = server.wait()
        raise SystemExit(exit_code)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
