import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


class PolicyHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 401:
            self.send_header("WWW-Authenticate", 'Bearer realm="alder-fixture"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.headers.get("Authorization") != "Bearer local-demo-key":
            self.reply(401, {"error": "invalid_credential"})
        elif self.path != "/policies/A":
            self.reply(404, {"error": "policy_not_found"})
        else:
            self.reply(200, {"source_id": "A-2026", "weekday_cutoff": "16:00"})


def request_policy(url: str, key: str) -> dict:
    request = Request(
        url,
        method="GET",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    opener = build_opener(ProxyHandler({}))
    with opener.open(request, timeout=2) as response:
        if response.headers.get_content_type() != "application/json":
            raise ValueError("Expected a JSON policy response")
        return json.load(response)


def main() -> None:
    key = os.environ.get("ALDER_DEMO_KEY", "local-demo-key")
    with HTTPServer(("127.0.0.1", 0), PolicyHandler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            policy = request_policy(f"{base_url}/policies/A", key)
            assert policy == {"source_id": "A-2026", "weekday_cutoff": "16:00"}
            print("Policy:", policy)
            for depot, supplied_key, expected in [("B", "bad-key", 401), ("B", key, 404)]:
                try:
                    request_policy(f"{base_url}/policies/{depot}", supplied_key)
                except HTTPError as error:
                    with error:
                        assert error.code == expected
                        print(f"GET /policies/{depot}: HTTP {error.code}")
                else:
                    raise AssertionError(f"Expected HTTP {expected}")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
