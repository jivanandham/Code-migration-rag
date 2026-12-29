"""The web UI's server: safety, the live event stream, approval and stopping."""
import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from migrator.config import Config  # noqa: E402
from migrator.contracts import Mapping, SymbolRef  # noqa: E402
from migrator.graph import neo4j_server  # noqa: E402
from migrator.graph.code_graph import CodeGraph  # noqa: E402
from migrator.ui.server import create_app  # noqa: E402

from .test_cli_migrate import project, run as cli  # noqa: E402,F401  (fixture)
from .test_improvements import FakeDriver  # noqa: E402

FORM = {"source": "src", "target": "out", "lang": "python", "target_lang": "python"}


@pytest.fixture
def ui(project):  # noqa: F811
    root, models = project
    app = create_app(Config.from_yaml(root / "config.yaml"), "secret", 8765)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.get("/?token=secret")
    yield root, models, client
    if app.state.run:
        app.state.run.stop()
        app.state.run._thread.join(20)


def wait(client, done, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        state = client.get("/api/run").json()
        if done(state):
            return state
        time.sleep(0.05)
    raise AssertionError(f"timed out in state {state['status']}: {state['error']}")


def over(state):
    return state["status"] in ("finished", "stopped", "failed")


def events(client, after=0):
    lines = client.get(f"/api/events?after={after}").text.splitlines()
    return [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: {}"]


def test_only_this_browser_on_this_machine_gets_in(project):  # noqa: F811
    app = create_app(Config(), "secret", 8765)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    assert client.get("/api/run").status_code == 401
    assert client.get("/?token=wrong").status_code == 401
    cookie = client.get("/?token=secret", follow_redirects=False).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/api/run").status_code == 200
    assert client.get("/api/run", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/run", json=FORM, headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/history/..%2F..%2Fsecret").status_code in (404, 409)


def test_a_run_streams_every_step_and_ends_as_the_snapshot_says(ui):
    root, _, client = ui
    assert client.post("/api/run", json=FORM).status_code == 200
    final = wait(client, over)
    assert final["status"] == "finished", final["error"]
    assert {u["status"] for u in final["units"]} == {"migrated"}
    assert ["billing.Invoice", "billing.apply_tax"] in final["dependencies"]
    assert final["graph"]["counts"] == {"units": 4, "dependencies": len(final["dependencies"]), "files": 1, "mappings": 4}
    seen = events(client)
    started = [e["current"]["step"] for e in seen if e["type"] == "step_started" and e["current"]["unit"] == "billing.apply_tax"]
    assert started == ["retrieve", "translate", "code_review", "verify"]
    assert [e["step"] for e in seen if e["type"] == "step_done"] == final["steps"]
    assert events(client, after=len(seen) - 1) == seen[-1:]  # a reconnect continues where it was
    detail = client.get("/api/run/unit", params={"id": "billing.apply_tax"}).json()
    assert "return amount * RATE" in detail["source"] and detail["tests"]["passed"]
    assert detail["changes"][0]["path"] == "billing.py"

    [past] = client.get("/api/history").json()
    assert (past["migrated"], past["units"]) == (4, 4)
    old = client.get(f"/api/history/{past['id']}").json()
    assert (old["status"], old["dependencies"]) == ("finished", final["dependencies"])
    assert old["ended_at"] and len(old["steps"]) == len(final["steps"])


@pytest.mark.parametrize("approved", [True, False])
def test_risky_changes_wait_for_an_answer(ui, approved):
    root, models, client = ui
    models.path = "auth.py"
    client.post("/api/run", json=FORM)
    state = wait(client, lambda s: s["waiting"] or over(s))
    uid = state["waiting"]
    assert uid and not (root / "out" / "auth.py").exists()
    detail = client.get("/api/run/unit", params={"id": uid}).json()
    assert detail["risks"] and any(line.startswith("+") for line in detail["changes"][0]["diff"])
    assert client.post("/api/run/answer", json={"unit": "other", "approved": True}).status_code == 409
    assert client.post("/api/run/answer", json={"unit": uid, "approved": approved}).status_code == 200
    state = wait(client, lambda s: s["waiting"] not in ("", uid) or over(s))
    unit = next(u for u in state["units"] if u["id"] == uid)
    assert unit["status"] == ("migrated" if approved else "escalated")
    assert (root / "out" / "auth.py").exists() is approved


def test_stop_ends_between_steps_and_leaves_the_rest_untouched(ui):
    root, models, client = ui
    models.on_review = lambda: client.post("/api/run/stop")
    client.post("/api/run", json=FORM)
    state = wait(client, over)
    assert state["status"] == "stopped"
    assert {u["status"] for u in state["units"]} == {"pending"}
    assert not (root / "out" / "billing.py").exists()


def test_only_one_run_at_a_time_and_problems_are_explained(ui):
    root, models, client = ui
    models.path = "auth.py"  # keeps the run waiting
    client.post("/api/run", json=FORM)
    assert "already running" in client.post("/api/run", json=FORM).json()["error"]
    client.post("/api/run/stop")
    wait(client, over)
    client.post("/api/run", json={**FORM, "source": "missing"})
    state = wait(client, over)
    assert state["status"] == "failed" and "does not exist" in state["error"]
    results = {c["name"]: c for c in client.post("/api/check", json=FORM).json()}
    assert all(c["ok"] for c in results.values()), results
    (root / "out" / "test_smoke.py").unlink()
    results = {c["name"]: c for c in client.post("/api/check", json={**FORM, "source": "out"}).json()}
    assert not results["Source code"]["ok"] and "has no tests" in results["Tests in the target"]["detail"]


def test_a_run_cut_off_by_a_crash_is_not_shown_as_working(tmp_path):
    from migrator.contracts import MigrationState, UnitState
    from migrator.ui.runs import past_run
    unit = UnitState(unit=SymbolRef(name="f", kind="function", file_path="a.py", qualified_name="a.f"), status="in_progress")
    config = Config()
    config.observability.trace_dir = str(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "run_abc.json").write_text(MigrationState(run_id="abc", source_language="python", target_language="java", units=[unit]).model_dump_json())
    run = past_run(config, "abc")
    assert (run["status"], run["units"][0]["status"]) == ("stopped", "pending")


# ── Graph database ───────────────────────────────────────────────────────

def test_projects_do_not_overwrite_each_other_in_neo4j():
    unit = SymbolRef(name="f", kind="function", file_path="a.py", qualified_name="a.f")
    ids = set()
    for name in ("one", "two"):
        driver = FakeDriver()
        graph = CodeGraph(driver=driver, project=name)
        graph.clear_project()
        graph.add_symbol(unit)
        graph.set_status(unit, "migrated")
        graph.link_targets(unit, ["a.ts"])
        assert all(p.get("project", name) == name for _, p in driver.queries)
        ids |= {p["id"] for _, p in driver.queries if "id" in p}
    assert len(ids) == 2


def test_neo4j_password_is_generated_and_private(tmp_path, monkeypatch):
    monkeypatch.setenv("MIG_HOME", str(tmp_path / "home"))
    calls = []

    def docker(*args, timeout=60, env=None):
        calls.append((args, env))
        return neo4j_server.subprocess.CompletedProcess(args, 1 if args[0] == "inspect" else 0, "", "")

    monkeypatch.setattr(neo4j_server, "_docker", docker)
    monkeypatch.setattr(neo4j_server, "is_reachable", lambda cfg: True)
    neo4j_server.start(Config().neo4j)
    password = neo4j_server.password_file().read_text()
    assert len(password) > 20 and neo4j_server.password_file().stat().st_mode & 0o077 == 0
    args, env = calls[-1]
    assert password not in " ".join(args) and env["NEO4J_AUTH"] == f"neo4j/{password}"
    assert [a for a in args if ":7687" in a] == ["127.0.0.1:7687:7687"]


def test_real_neo4j_holds_the_graph():
    """Runs when `mig db start` has been used on this machine."""
    from migrator.graph.neo4j_server import connection
    graph = CodeGraph(use_neo4j=True, neo4j_config=connection(Config().neo4j), project="mig-test-project")
    if graph.backend != "neo4j":
        pytest.skip("Neo4j is not running")
    a, b = (SymbolRef(name=n, kind="function", file_path="a.py", qualified_name=f"a.{n}") for n in "ab")
    try:
        graph.clear_project()
        for unit in (a, b):
            graph.add_symbol(unit)
        graph.add_relation(a, b, "calls")
        graph.record_mapping(Mapping(id="mig-test-mapping", source_construct="x", target_construct="y", construct_kind="function"))
        graph.set_status(b, "migrated")
        graph.link_targets(b, ["b.ts"])
        graph.link_mapping(b, "mig-test-mapping")
        counts = graph.counts()
        assert not graph.neo4j_error
        assert (counts["units"], counts["dependencies"], counts["files"]) == (2, 1, 1)
        with graph._neo4j.session() as session:
            row = session.run("MATCH (s:Symbol {project: 'mig-test-project', status: 'migrated'})-[:LEARNED]->(m) "
                              "MATCH (s)-[:MIGRATED_TO]->(f) RETURN s.name AS name, f.path AS path, m.id AS mapping").single()
        assert dict(row) == {"name": "b", "path": "b.ts", "mapping": "mig-test-mapping"}
    finally:
        graph._neo4j_write("MATCH (m:Mapping {id: 'mig-test-mapping'}) DETACH DELETE m")
        graph.clear_project()
        graph.close()
