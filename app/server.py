"""アプリの窓口（このパソコンの中だけで動く小さなウェブサーバー）。

画面（web/）はブラウザで開き、脳とのやりとりはこのサーバーを通す。
外のネットワークには出ない。127.0.0.1 だけで待ち受ける。
"""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

WEB = Path(__file__).resolve().parent / "web"


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def dumps(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, default=_default).encode("utf-8")


def make_handler(mind, bus):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Amadeus/0.1"

        def log_message(self, *args):  # 端末を静かに保つ
            pass

        # ---- 共通 ----------------------------------------------------------
        def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, dumps(obj))

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}

        # ---- GET -----------------------------------------------------------
        def do_GET(self) -> None:
            url = urlparse(self.path)
            p = url.path
            if p == "/api/stream":
                return self._stream()
            if p == "/api/init":
                return self._json(mind.init_payload())
            if p == "/api/profile":
                return self._json(mind.profile())
            if p == "/api/graph":
                return self._json(mind.graph())
            if p == "/api/assoc":
                w = parse_qs(url.query).get("word", [""])[0]
                return self._json(mind.associations(w) if mind.brain else {})
            if p == "/api/experiences":
                text = mind.exp_path.read_text(encoding="utf-8") if mind.exp_path.exists() else ""
                return self._json({"lines": [l for l in text.splitlines() if l.strip() and not l.startswith("#")]})
            return self._static(p)

        def _static(self, p: str) -> None:
            if p in ("", "/"):
                p = "/index.html"
            f = (WEB / p.lstrip("/")).resolve()
            if WEB not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(200, f.read_bytes(), ctype)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = bus.subscribe()
            try:
                self.wfile.write(b"retry: 1500\n\n")
                self.wfile.flush()
                while not mind.stop.is_set():
                    try:
                        ev, data = q.get(timeout=10)
                        chunk = b"event: " + ev.encode() + b"\ndata: " + dumps(data) + b"\n\n"
                    except queue.Empty:
                        chunk = b": ping\n\n"
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                bus.unsubscribe(q)

        # ---- POST ----------------------------------------------------------
        def do_POST(self) -> None:
            p = urlparse(self.path).path
            b = self._body()
            if p == "/api/birth":
                mind.birth(str(b.get("name", "")).strip()[:20])
                return self._json(mind.init_payload())
            if mind.brain is None:
                return self._json({"error": "まだ生まれていません"}, 400)
            if p == "/api/say":
                text = str(b.get("text", "")).strip()[:200]
                return self._json(mind.say(text) if text else {})
            if p == "/api/feedback":
                return self._json({"message": mind.feedback(bool(b.get("good")))})
            if p == "/api/teach":
                return self._json({"message": mind.teach(str(b.get("text", "")).strip()[:200])})
            if p == "/api/read":
                return self._json({"message": mind.read_file(str(b.get("file", "")), int(b.get("reps", 5)))})
            if p == "/api/sleep":
                return self._json({"message": mind.sleep_now()})
            if p == "/api/experience":
                return self._json({"message": mind.add_experience(str(b.get("text", "")).strip()[:200])})
            if p == "/api/rebuild":
                return self._json({"message": mind.rebuild_thinker()})
            if p == "/api/initiate":
                m = mind.initiate(force=True)
                return self._json(m or {"message": "言いたいことが見つからないようです"})
            if p == "/api/settings":
                for k, v in b.items():
                    if hasattr(mind.settings, k):
                        setattr(mind.settings, k, bool(v))
                mind.save()
                return self._json(mind.settings.to_dict())
            if p == "/api/reset":
                if str(b.get("confirm", "")) != mind.name:
                    return self._json({"error": "名前が一致しません"}, 400)
                mind.reset()
                return self._json(mind.init_payload())
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(mind, bus, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(mind, bus))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
