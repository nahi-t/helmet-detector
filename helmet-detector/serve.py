from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

class IsolatedHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

if __name__ == "__main__":
    print("Serving at http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), IsolatedHandler).serve_forever()