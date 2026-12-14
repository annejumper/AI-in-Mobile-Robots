"""Serve Chris's web pages (../web) from the UNO Q itself.

    https://chrisbust.local:8443   over Wi-Fi (laptop on the same network as the board)
    http://localhost:8000          over the USB cable, after `adb forward tcp:8000 tcp:8000`

Browsers only allow the webcam on https pages or on localhost, hence both.
The https certificate is made on the board the first time (self-signed, so
the browser warns once: Advanced -> Proceed).

The pages still run in the laptop's browser: hand tracking, the drawing and
the music happen there. The board only stores and sends the files.
"""
import functools
import http.server
import os
import ssl
import subprocess
import threading

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
CERT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "certs")
HTTP_PORT, HTTPS_PORT = 8000, 8443


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript",
                      ".wasm": "application/wasm", ".task": "application/octet-stream",
                      ".mp3": "audio/mpeg"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")    # a redeployed page shows up on reload
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self):
        """Plain files, plus byte ranges so the browser can seek in the music."""
        rng = self.headers.get("Range", "")
        path = self.translate_path(self.path)
        if not rng.startswith("bytes=") or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start_s, _, end_s = rng[6:].split(",")[0].partition("-")
        try:
            start = int(start_s) if start_s else max(0, size - int(end_s))
            end = min(int(end_s), size - 1) if start_s and end_s else size - 1
        except ValueError:
            return super().send_head()
        if start >= size or start > end:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._left = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        left = getattr(self, "_left", None)
        if left is None:
            return super().copyfile(source, outputfile)
        while left > 0:
            chunk = source.read(min(65536, left))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)

    def log_message(self, *args):          # keep the app log for Chris, not page requests
        pass


def make_cert():
    """Self-signed certificate for chrisbust.local and localhost. Opened by IP
    address instead, the browser warns about the name too; Proceed still works."""
    os.makedirs(CERT_DIR, exist_ok=True)
    cert, key = os.path.join(CERT_DIR, "cert.pem"), os.path.join(CERT_DIR, "key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        return cert, key
    names = ["DNS:chrisbust.local", "DNS:localhost", "IP:127.0.0.1"]
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                    "-keyout", key, "-out", cert, "-subj", "/CN=chrisbust.local",
                    "-addext", "subjectAltName=" + ",".join(names)],
                   check=True, capture_output=True)
    return cert, key


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start(log=print):
    handler = functools.partial(Handler, directory=os.path.realpath(WEB_DIR))
    http_srv = Server(("0.0.0.0", HTTP_PORT), handler)
    threading.Thread(target=http_srv.serve_forever, daemon=True).start()
    try:
        cert, key = make_cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        https_srv = Server(("0.0.0.0", HTTPS_PORT), handler)
        https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)
        threading.Thread(target=https_srv.serve_forever, daemon=True).start()
        log(f"web page: https://chrisbust.local:{HTTPS_PORT} (Wi-Fi) or "
            f"http://localhost:{HTTP_PORT} (USB, after adb forward tcp:{HTTP_PORT} tcp:{HTTP_PORT})")
    except Exception as exc:
        log(f"web page: http only on port {HTTP_PORT} (https failed: {exc})")
