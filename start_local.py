"""Локальный запуск Streamlit. Тестовая ссылка отдаёт только встроенный ролик без людей."""
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Example(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/food.mp4":
            self.send_error(404)
            return
        data = (ROOT / "demo/food.mp4").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    os.chdir(ROOT)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from streamlit.web import cli
    with ThreadingHTTPServer(("127.0.0.1", 0), Example) as http:
        os.environ["DISCIPLINE_EXAMPLE_URL"] = f"http://127.0.0.1:{http.server_port}/food.mp4"
        threading.Thread(target=http.serve_forever, daemon=True).start()
        sys.argv = ["streamlit", "run", str(ROOT / "app.py"), "--server.address=127.0.0.1",
                    "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
        try:
            cli.main()
        finally:
            http.shutdown()


if __name__ == "__main__":
    main()
