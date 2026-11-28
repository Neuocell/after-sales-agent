"""Stdlib HTTP server for the AgentGym environment routes.

Routes match the current AgentGym custom-env tutorial:

- ``POST /create`` -> ``{"id": int}``
- ``POST /reset`` body ``{"id", "data_idx"}`` -> observation, reward, done
- ``POST /step`` body ``{"id", "action"}`` -> observation, reward, done
- ``GET /observation?id=`` -> ``{"observation": str}``
- ``POST /close`` body ``{"id"}`` -> ``{"closed": bool}``

No AgentGym package and no third-party web framework. The process does
not write traces. Point ``--cases`` at train or eval explicitly.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class EnvPool:
    def __init__(self, cases: list[dict], *, max_steps: int = 8):
        if not cases:
            raise ValueError("environment server requires at least one case")
        self.cases = list(cases)
        self.max_steps = max_steps
        self._lock = threading.Lock()
        self._max_id = 0
        self.envs: dict = {}
        self.locks: dict[int, threading.Lock] = {}

    def create(self) -> dict:
        from after_sales.agentgym_env import AfterSalesGymEnv

        with self._lock:
            env_id = self._max_id
            self._max_id += 1
            self.locks[env_id] = threading.Lock()
        env = AfterSalesGymEnv(self.cases, max_steps=self.max_steps)
        with self.locks[env_id]:
            env.reset(0)
        with self._lock:
            self.envs[env_id] = env
        return {"id": env_id}

    def reset(self, env_id: int, data_idx: int) -> dict:
        env, lock = self._get(env_id)
        with lock:
            observation = env.reset(data_idx)
        return {"observation": observation, "reward": 0.0, "done": False}

    def step(self, env_id: int, action: str) -> dict:
        env, lock = self._get(env_id)
        with lock:
            observation, reward, done, _info = env.step(action)
        return {"observation": observation, "reward": reward, "done": done}

    def observation(self, env_id: int) -> dict:
        env, lock = self._get(env_id)
        with lock:
            return {"observation": env.observe()}

    def close(self, env_id: int) -> dict:
        with self._lock:
            self.envs.pop(env_id, None)
            self.locks.pop(env_id, None)
        return {"closed": True}

    def _get(self, env_id: int):
        env = self.envs.get(env_id)
        lock = self.locks.get(env_id)
        if env is None or lock is None:
            raise KeyError(f"unknown environment id {env_id}")
        return env, lock


def make_server(cases: list[dict], host: str = "127.0.0.1", port: int = 8000, *, max_steps: int = 8):
    pool = EnvPool(cases, max_steps=max_steps)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/observation":
                self._send(404, {"error": "not_found"})
                return
            query = parse_qs(parsed.query)
            try:
                env_id = int(query["id"][0])
                payload = pool.observation(env_id)
            except (KeyError, IndexError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, payload)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
                return
            try:
                if parsed.path == "/create":
                    payload = pool.create()
                elif parsed.path == "/reset":
                    payload = pool.reset(int(body["id"]), int(body.get("data_idx", 0)))
                elif parsed.path == "/step":
                    payload = pool.step(int(body["id"]), str(body.get("action", "")))
                elif parsed.path == "/close":
                    payload = pool.close(int(body["id"]))
                else:
                    self._send(404, {"error": "not_found"})
                    return
            except KeyError as exc:
                self._send(404, {"error": str(exc)})
                return
            except (IndexError, TypeError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, payload)

        def log_message(self, fmt: str, *args) -> None:
            return

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            if not raw:
                return {}
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.pool = pool  # type: ignore[attr-defined]
    return httpd
