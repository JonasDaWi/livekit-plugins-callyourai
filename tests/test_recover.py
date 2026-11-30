"""The plugin asks for another worker when the avatar leaves the room on its own."""

import asyncio

from livekit.plugins import callyourai
from livekit.plugins.callyourai import avatar as module


class FakeParticipant:
    def __init__(self, identity: str) -> None:
        self.identity = identity


class FakeLocal:
    identity = "agent-1"


class FakeRoom:
    name = "room-1"
    local_participant = FakeLocal()

    def __init__(self) -> None:
        self.remote_participants: dict = {}

    def isconnected(self) -> bool:
        return True


def _avatar(calls: list, answers: list) -> callyourai.AvatarSession:
    avatar = callyourai.AvatarSession(avatar_id="a1", api_key="k")
    avatar.session_id = "s1"
    avatar._room = FakeRoom()
    avatar._livekit = ("wss://lk", "key", "secret-of-at-least-32-characters-xx")

    async def call(method, path, body=None):
        calls.append((method, path, body))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    avatar._call = call
    return avatar


def test_a_lost_avatar_is_recovered_with_a_fresh_token_and_retries_while_no_worker_is_free(monkeypatch):
    monkeypatch.setattr(module, "RECOVER_GRACE_SECONDS", 0)
    monkeypatch.setattr(module.asyncio, "sleep", _no_sleep)
    calls: list = []
    busy = callyourai.CallyouraiError(503, "no_capacity", "busy")
    avatar = _avatar(calls, [busy, {"status": "live", "recovered": True}])
    events = []
    avatar.on("avatar_lost", lambda: events.append("lost"))
    avatar.on("avatar_recovered", lambda: events.append("recovered"))

    async def run():
        avatar._on_participant_disconnected(FakeParticipant("callyourai-avatar"))
        await avatar._recovering

    asyncio.run(run())
    assert [c[1] for c in calls] == ["/v1/sessions/s1/recover"] * 2
    assert calls[-1][2]["livekit_url"] == "wss://lk" and calls[-1][2]["livekit_token"]
    assert events == ["lost", "recovered"]


def test_other_participants_leaving_and_a_closing_session_change_nothing(monkeypatch):
    calls: list = []
    avatar = _avatar(calls, [])
    avatar._on_participant_disconnected(FakeParticipant("someone-else"))
    avatar._closing = True
    avatar._on_participant_disconnected(FakeParticipant("callyourai-avatar"))
    assert avatar._recovering is None and calls == []


def test_an_avatar_already_back_in_the_room_is_not_moved_again(monkeypatch):
    monkeypatch.setattr(module, "RECOVER_GRACE_SECONDS", 0)
    calls: list = []
    avatar = _avatar(calls, [])
    avatar._room.remote_participants["callyourai-avatar"] = FakeParticipant("callyourai-avatar")

    async def run():
        avatar._on_participant_disconnected(FakeParticipant("callyourai-avatar"))
        await avatar._recovering

    asyncio.run(run())
    assert calls == []


_real_sleep = asyncio.sleep


async def _no_sleep(_seconds):
    await _real_sleep(0)


def test_a_lost_avatar_gets_a_fresh_output_that_holds_new_speech(monkeypatch):
    monkeypatch.setattr(module, "RECOVER_GRACE_SECONDS", 0)
    monkeypatch.setattr(module.asyncio, "sleep", _no_sleep)
    calls: list = []
    avatar = _avatar(calls, [])
    avatar._room.remote_participants = {"callyourai-avatar": FakeParticipant("callyourai-avatar")}  # already back
    done: list = []

    class OldOutput:
        def flush(self):
            done.append("flush")

        def clear_buffer(self):
            done.append("clear")

    avatar._audio = OldOutput()
    avatar._agent_session = object()
    monkeypatch.setattr(avatar, "_attach", lambda session: done.append("attach"))
    asyncio.run(avatar._recover())
    assert done == ["flush", "clear", "attach"]
    assert calls == []


def test_a_queued_avatar_without_video_leaves_the_agents_voice_in_place(monkeypatch):
    calls: list = []
    avatar = _avatar(calls, [{}])
    attached: list = []
    events: list = []

    async def yes(*args, **kwargs):
        return True

    async def no(*args, **kwargs):
        return False

    monkeypatch.setattr(avatar, "_wait_until_started", yes)
    monkeypatch.setattr(avatar, "_wait_for_video", no)
    monkeypatch.setattr(avatar, "_attach", lambda session: attached.append(session))
    avatar.on("avatar_unavailable", lambda: events.append("unavailable"))
    asyncio.run(avatar._join_when_ready(object()))
    assert attached == [] and events == ["unavailable"]
    assert calls == [("DELETE", "/v1/sessions/s1", None)]
    assert avatar.session_id is None


def test_the_upstream_exception_name_is_the_same_class():
    assert callyourai.CallyouraiAPIError is callyourai.CallyouraiError
