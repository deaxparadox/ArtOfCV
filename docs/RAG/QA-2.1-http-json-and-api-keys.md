# 2.1 HTTP requests, JSON bodies, and API keys

The Alder assistant can answer from the dispatch handbook when an engineer pastes in an excerpt. To serve the support desk, the backend has to fetch the policy and deliver it to the model on every relevant request. The first automated lookup fails before the model sees anything. The engineer has a depot ID and a credential. Which belongs where, and what should the service do with the reply?

## Follow one policy lookup over HTTP

An **application programming interface (API)** is a contract that lets one program make requests of another. **HTTP**, the Hypertext Transfer Protocol, defines how a client sends a request and how a server responds. **HTTPS** uses TLS, a protocol that protects data in transit and verifies the server's identity when certificate validation succeeds. The API's **endpoint** is the operation at a particular method and URL. Here, `GET /policies/A` retrieves an existing depot policy. For a model request, a provider commonly uses `POST` because it receives input to process and may create a new response. The HTTP method expresses the intended operation. The API documentation defines the fields available for that operation.

A request consists of its method and target, **headers** carrying metadata, and an optional **body**. Alder places the depot in the path, `/policies/A`, and sends an `Authorization` header. An `Accept: application/json` header says the client can receive JSON. The server's `Content-Type: application/json` describes what it actually returned. For a POST that sends JSON, set the request's `Content-Type` too. Serialize a dictionary with `json.dumps` before encoding it as UTF-8 bytes. [Section 1.7](QA-1.7-structured-outputs.md) separated valid JSON from a valid answer. The same distinction applies to a data API response. The returned JSON must conform to the operation's expected fields.

HTTP responses have a **status code**. `200 OK` is a success for this lookup. `401 Unauthorized` means the request lacks valid authentication. `403 Forbidden` means the server refuses the request, for example because an authenticated caller lacks permission. `404 Not Found` means the server did not find the resource or declines to reveal that it exists. Alder treats a missing policy as a lookup outcome and a rejected service credential as a configuration failure. Showing both as “the handbook has no cutoff” would hide an authentication problem.

## Keep the service's credential on the service

A **bearer** credential grants access to whoever possesses it, subject to the server's checks. Many APIs carry a key or token as `Authorization: Bearer <credential>`. Follow the provider's convention. An **environment variable** is a name-value setting available to a running process. Reading a key there separates it from source code. In production, a secret manager can supply it at runtime and support rotation, which means replacing a key and revoking the old one. Avoid exposing the value in URLs, client-side code, prompts, or logs. A request ID and status code are usually enough to correlate a failure without logging the header. The service credential authenticates Alder to its provider. The application still has to check which depot policy the employee may read.

## Run the lookup on the loopback interface

This Python 3.13 demonstration binds the server to `127.0.0.1`, an address reachable on the same machine. Port `0` asks the OS for a free port. The fixture uses plain HTTP and a dummy key for local testing. A production client uses HTTPS with certificate verification, a trusted endpoint, and a real secret supplied at runtime. The fixture uses the standard library's teaching server and disables proxy discovery for this local exchange.

The handler checks the authorization header before looking up the path. If it matches, `json.dumps(...).encode("utf-8")` turns the policy into response bytes. The client calls `request_policy` with the URL and key, sends a GET with the two headers, and uses `json.load` to decode the success body. The failure cases catch `HTTPError` using its status code. The result differs even though the JSON error responses are all parsable.

Run [`ch2_1_http_json_and_api_keys.py`](code/ch2_1_http_json_and_api_keys.py) from `docs/RAG/code` with `.venv/bin/python ch2_1_http_json_and_api_keys.py`.

```python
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
```

```text
Policy: {'source_id': 'A-2026', 'weekday_cutoff': '16:00'}
GET /policies/B: HTTP 401
GET /policies/B: HTTP 404
```

## Try it yourself

The service sends a bad key to `/policies/B`, a path the local server does not recognize. Which status comes back? What changes if the service uses the fixture's valid key?

**Solution.** The credential check happens first, so the bad key gets 401. With a valid key, the server reaches the path check and returns 404. The backend can now distinguish a rejected service credential from a missing record.

The data request returns one complete JSON document. [Section 2.2](QA-2.2-request-lifecycle-and-streaming.md) follows a model request that can deliver its answer in several events.

## Sources

- [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html), June 2022. Defines methods, content metadata, HTTPS semantics, and response statuses.
- [RFC 8259: The JavaScript Object Notation Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259.html), December 2017. Defines JSON and its interoperable UTF-8 encoding.
- [RFC 6750: Bearer Token Usage](https://www.rfc-editor.org/rfc/rfc6750.html#section-2.1), October 2012. Documents the authorization header convention and the need to protect bearer credentials.
- [OpenAI API Reference: Authentication](https://developers.openai.com/api/reference/overview#authentication). Shows a real provider's server-side key and bearer header conventions.

Verified on: 2026-12-16
