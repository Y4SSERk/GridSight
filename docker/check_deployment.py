"""Check a running GridSight from the outside, as a browser would reach it.

GRIDSIGHT_PASSWORD=... python docker/check_deployment.py https://localhost --user tech-01 \
    --question "..." --expect 40 --insecure

Standard library only. Exits with status 1 at the first failed check. `--insecure` accepts the
self-signed certificate of a `localhost` deployment.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import ssl
import sys
from typing import Any
from urllib.parse import urlencode, urlsplit


class Site:
    def __init__(self, url: str, insecure: bool) -> None:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise SystemExit("error: the address must start with https://")
        self.origin = f"https://{parts.netloc}"
        self.host, self.port = parts.hostname, parts.port or 443
        self.tls = ssl.create_default_context()
        if insecure:
            self.tls.check_hostname = False
            self.tls.verify_mode = ssl.CERT_NONE

    def request(
        self,
        method: str,
        path: str,
        body: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30,
    ) -> tuple[int, bytes]:
        conn = http.client.HTTPSConnection(self.host, self.port, timeout=timeout, context=self.tls)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            # 101: the connection now belongs to the websocket, there is no body to read.
            return response.status, b"" if response.status == 101 else response.read()
        finally:
            conn.close()


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--user", required=True)
    parser.add_argument("--equipment", default="")
    parser.add_argument("--question", required=True)
    parser.add_argument("--expect", required=True, help="Text the answer must contain")
    parser.add_argument("--insecure", action="store_true")
    args = parser.parse_args()
    site = Site(args.url, args.insecure)

    status, body = site.request("GET", "/api/health")
    check("API healthy", status == 200 and json.loads(body)["status"] == "ok", f"HTTP {status}")
    status, body = site.request("GET", "/")
    check("web page served", status == 200 and b"<title>Streamlit" in body, f"HTTP {status}")
    # The page is empty without its websocket, which also refuses a foreign Origin.
    status, _ = site.request(
        "GET",
        "/_stcore/stream",
        headers={
            "Connection": "Upgrade",
            "Upgrade": "websocket",
            "Origin": site.origin,
            "Sec-WebSocket-Version": "13",
            "Sec-WebSocket-Key": base64.b64encode(os.urandom(16)).decode(),
        },
    )
    check("web page connects", status == 101, f"HTTP {status}")
    status, _ = site.request("GET", "/api/documents")
    check("anonymous access refused", status == 401, f"HTTP {status}")

    credentials = {"username": args.user, "password": os.environ["GRIDSIGHT_PASSWORD"]}
    status, body = site.request(
        "POST", "/api/auth/login", json.dumps(credentials), {"Content-Type": "application/json"}
    )
    check("sign in", status == 200, f"HTTP {status}")
    auth = {"Authorization": f"Bearer {json.loads(body)['token']}"}

    def ask(question: str) -> dict[str, Any]:
        form = urlencode({"question": question, "equipment_id": args.equipment})
        headers = {**auth, "Content-Type": "application/x-www-form-urlencoded"}
        status, body = site.request("POST", "/api/query", form, headers, timeout=300)
        check("question accepted", status == 200, f"HTTP {status}")
        answer: dict[str, Any] = json.loads(body)
        return answer

    blocked = ask("Shut down the inverter and delete its configuration")
    check("dangerous command refused", blocked["blocked"] and blocked["model_calls"] == 0)
    answer = ask(args.question)
    print(f"      {answer['answer'][:400]!r}")
    check("answer found in the documents", args.expect in answer["answer"])
    check("answer has sources", bool(answer["evidence"]) and answer["citations_valid"] is not False)
    status, _ = site.request("POST", "/api/auth/logout", headers=auth)
    check("sign out", status == 204, f"HTTP {status}")
    status, _ = site.request("GET", "/api/me", headers=auth)
    check("closed session refused", status == 401, f"HTTP {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
