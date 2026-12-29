"""Start and stop llama-server with the existing adapter (LoRA 0) and ours (LoRA 1)."""
import contextlib
import subprocess
import time
import urllib.request


@contextlib.contextmanager
def serve(exe, model, existing, ours, log, port=8090):
    command = [exe, "-m", model, "--lora", existing, "--lora", ours, "-ngl", "99", "-c", "65536", "-np", "4",
               "--host", "127.0.0.1", "--port", str(port), "--jinja"]
    with open(log, "w") as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server stopped, see {log}")
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"llama-server did not become ready, see {log}")
            yield
        finally:
            process.terminate()
            process.wait(30)
