import socket, subprocess, sys, time
from pathlib import Path
import webview

HERE = Path(__file__).parent
NOTEBOOK = "peem_app.ipynb"

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

port = free_port()
proc = subprocess.Popen([
    sys.executable, "-m", "voila", str(NOTEBOOK),
    f"--port={port}", "--no-browser",
    "--Voila.ip=127.0.0.1",
    "--VoilaConfiguration.show_tracebacks=True",
], cwd=HERE)

# wait for the server to come up
for _ in range(240):
    if proc.poll() is not None:
        sys.exit("voila stopped during start-up, see the message above")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            break
    except OSError:
        time.sleep(0.25)

try:
    webview.create_window("PEEM analysis", f"http://127.0.0.1:{port}/",
                          width=1600, height=1000)
    webview.start()
finally:
    proc.terminate()
