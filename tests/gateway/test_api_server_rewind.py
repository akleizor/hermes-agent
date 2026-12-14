"""POST /api/sessions/{session_id}/rewind exposes Hermes's native atomic user-turn rewind."""

from __future__ import annotations

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def session_db(tmp_path, api_store):
    db = open_persistence(profile_scope(home=tmp_path))
    api_store(db)
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._home_stores[str(get_hermes_home())] = session_db
    yield adapter
    adapter._close_cached_session_dbs()


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
    app.router.add_post("/api/sessions/{session_id}/rewind", adapter._handle_rewind_session)
    return app


@pytest.mark.asyncio
async def test_rewind_by_message_id_truncates_target_and_later_turns(adapter, session_db):
    sid = "stark_0123456789abcdef"
    seed_session(session_db, session_id=sid, source="stark", model="test-model")
    seed_messages(
        session_db,
        sid,
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
        {"role": "user", "content": "third question"},
        {"role": "assistant", "content": "third answer"},
    )
    async with TestClient(TestServer(_app(adapter))) as client:
        msgs = await (await client.get(f"/api/sessions/{sid}/messages")).json()
        second_user = next(m for m in msgs["data"] if m["content"] == "second question")

        resp = await client.post(f"/api/sessions/{sid}/rewind", json={"message_id": second_user["id"]})
        assert resp.status == 200
        body = await resp.json()
        assert body["object"] == "hermes.session.rewind"
        assert body["session_id"] == sid
        assert body["turns_undone"] == 2
        assert body["rewound_count"] == 4
        assert body["live_text"] == "second question"

        after = await (await client.get(f"/api/sessions/{sid}/messages")).json()
        assert [m["content"] for m in after["data"]] == ["first question", "first answer"]


@pytest.mark.asyncio
async def test_rewind_by_user_ordinal_and_error_cases(adapter, session_db):
    sid = "stark_fedcba9876543210"
    seed_session(session_db, session_id=sid, source="stark", model="test-model")
    seed_messages(
        session_db,
        sid,
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    )
    async with TestClient(TestServer(_app(adapter))) as client:
        msgs = await (await client.get(f"/api/sessions/{sid}/messages")).json()
        assistant_msg = next(m for m in msgs["data"] if m["role"] == "assistant")

        # Missing target -> 400
        r_bad = await client.post(f"/api/sessions/{sid}/rewind", json={})
        assert r_bad.status == 400

        # Non-user message id -> 404
        r_asst = await client.post(f"/api/sessions/{sid}/rewind", json={"message_id": assistant_msg["id"]})
        assert r_asst.status == 404

        # Negative ordinal -1 undoes newest user turn
        r_ok = await client.post(f"/api/sessions/{sid}/rewind", json={"user_ordinal": -1})
        assert r_ok.status == 200
        body = await r_ok.json()
        assert body["turns_undone"] == 1
        assert body["live_text"] == "hello"

        after = await (await client.get(f"/api/sessions/{sid}/messages")).json()
        assert after["data"] == []
