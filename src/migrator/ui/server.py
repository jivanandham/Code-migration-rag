"""Local web server for the UI.

It can write files and run code, so it listens on this machine only, needs the
token from the printed address, and refuses requests made by other websites.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import socket
import threading
import webbrowser
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import uvicorn
from fastapi import FastAPI, Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import Config
from ..graph import neo4j_server
from ..languages import LanguageError, all_languages, get_language
from ..service import Request, checks, describe_model
from . import runs

STATIC = Path(__file__).parent / "static"
COOKIE = "mig_ui"


class MigrationForm(BaseModel):
    source: str
    target: str
    lang: str
    target_lang: str

    def to_request(self) -> Request:
        return Request(
            self.source.strip(), self.target.strip(), get_language(self.lang).name, get_language(self.target_lang).name,
        )


class Answer(BaseModel):
    unit: str
    approved: bool


def create_app(config: Config, token: str, port: int) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.run = None
    starting = threading.Lock()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def guard(request: HttpRequest, call_next: Callable) -> Response:
        # The Host check stops other websites from reaching us through DNS tricks
        if request.headers.get("host") not in hosts:
            return PlainTextResponse("Wrong host", status_code=403)
        origin = request.headers.get("origin")
        if origin and origin not in {f"http://{h}" for h in hosts}:
            return PlainTextResponse("Wrong origin", status_code=403)
        given = request.query_params.get("token", "")
        if request.url.path == "/" and secrets.compare_digest(given.encode(), token.encode()):
            response: Response = RedirectResponse("/", status_code=303)
            response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
            return response
        if not secrets.compare_digest(request.cookies.get(COOKIE, "").encode(), token.encode()):
            return PlainTextResponse("Open the address that `mig ui` printed in the terminal.", status_code=401)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    async def problem(_: HttpRequest, error: Exception) -> JSONResponse:
        return JSONResponse({"error": str(error)}, status_code=409)

    for kind in (runs.RunError, LanguageError, neo4j_server.Neo4jServerError):
        app.add_exception_handler(kind, problem)

    def current() -> runs.Run:
        if app.state.run is None:
            raise runs.RunError("No migration has been started")
        return app.state.run

    # ── Setup ───────────────────────────────────────────────────────

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        return {
            "folder": str(Path.cwd()),
            "languages": [{"name": x.name, "title": x.title, "target": x.toolchain is not None,
                           "tests": list(x.toolchain.test_files) if x.toolchain else []} for x in all_languages()],
            "models": {tier: describe_model(getattr(config.models, tier)) for tier in ("cheap", "strong", "embedding")},
        }

    @app.get("/api/folders")
    def folders(path: str = "") -> dict[str, Any]:
        return runs.subfolders(path)

    @app.post("/api/check")
    def check(form: MigrationForm) -> list[dict[str, Any]]:
        return checks(config, form.to_request())

    @app.get("/api/graph-db")
    def graph_db() -> dict[str, Any]:
        running = neo4j_server.is_reachable(config.neo4j)
        return {"running": running, "url": neo4j_server.BROWSER_URL, "user": config.neo4j.username,
                "password_file": "" if config.neo4j.password else str(neo4j_server.password_file())}

    @app.post("/api/graph-db/start")
    def start_graph_db() -> dict[str, Any]:
        neo4j_server.start(config.neo4j)
        config.neo4j.enabled = True
        return graph_db()

    # ── The run ─────────────────────────────────────────────────────

    @app.post("/api/run")
    def start(form: MigrationForm) -> dict[str, Any]:
        with starting:
            if app.state.run is not None and app.state.run.active:
                raise runs.RunError("A migration is already running")
            app.state.run = runs.Run(config, form.to_request())
        return app.state.run.snapshot()

    @app.get("/api/run")
    def run() -> dict[str, Any] | None:
        return app.state.run.snapshot() if app.state.run else None

    @app.get("/api/run/unit")
    def unit(id: str) -> dict[str, Any]:
        return current().detail(id)

    @app.post("/api/run/answer")
    def answer(body: Answer) -> dict[str, bool]:
        current().answer(body.unit, body.approved)
        return {"ok": True}

    @app.post("/api/run/stop")
    def stop() -> dict[str, bool]:
        current().stop()
        return {"ok": True}

    @app.get("/api/events")
    async def events(request: HttpRequest, after: int = 0) -> StreamingResponse:
        # A reconnecting browser says itself where it was
        position = int(request.headers.get("last-event-id") or after)
        return StreamingResponse(_stream(current(), position), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    # ── Past runs ───────────────────────────────────────────────────

    @app.get("/api/history")
    def history() -> list[dict[str, Any]]:
        return runs.history(config)

    @app.get("/api/history/{run_id}")
    def past_run(run_id: str) -> dict[str, Any]:
        return runs.past_run(config, run_id)

    @app.get("/api/history/{run_id}/unit")
    def past_unit(run_id: str, id: str) -> dict[str, Any]:
        return runs.past_detail(config, run_id, id)

    @app.get("/")
    def index() -> Response:
        page = STATIC / "index.html"
        if not page.exists():
            return PlainTextResponse("The frontend is not built. Run: cd ui && npm install && npm run build", 500)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    app.mount("/", StaticFiles(directory=STATIC, check_dir=False))
    return app


async def _stream(run: runs.Run, position: int) -> AsyncIterator[str]:
    """Send every event after `position`, then new ones until the run ends."""
    idle = 0.0
    while True:
        batch = run.events[position:]
        for event in batch:
            position += 1
            yield f"id: {position}\ndata: {json.dumps(event)}\n\n"
        if not batch:
            if not run.active and position >= len(run.events):
                yield "event: end\ndata: {}\n\n"
                return
            idle += 0.1
            if idle >= 15:  # keeps the connection open, and notices when it is gone
                idle = 0.0
                yield ": waiting\n\n"
            await asyncio.sleep(0.1)


def serve(config: Config, port: int, open_browser: bool, say: Callable[[str], None]) -> None:
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            say(f"Port {port} is in use. Choose another one with --port")
            raise SystemExit(1)
    token = secrets.token_urlsafe(24)
    url = f"http://127.0.0.1:{port}/?token={token}"
    say(f"The UI is at {url}")
    say("It only works on this machine. Press Ctrl+C to close it; this also ends a running migration.")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app = create_app(config, token, port)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)
