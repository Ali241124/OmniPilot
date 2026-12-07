import threading
import time

from omnipilot import daemon


def test_ollama_warmup_runs_off_the_main_thread(monkeypatch):
    finished = threading.Event()

    def slow_ollama(wait_seconds: float = 25.0) -> str:
        time.sleep(2.0)
        finished.set()
        return "started"

    monkeypatch.setattr(daemon, "ensure_ollama", slow_ollama)

    start = time.monotonic()
    thread = daemon.ensure_ollama_async()
    elapsed = time.monotonic() - start

    assert elapsed < 0.5, "startup must not wait for Ollama"
    assert thread.daemon is True
    assert finished.wait(5.0), "warmup should still complete in the background"


def test_ollama_warmup_survives_a_missing_ollama(monkeypatch):
    def boom(wait_seconds: float = 25.0) -> str:
        raise OSError("ollama missing")

    monkeypatch.setattr(daemon, "ensure_ollama", boom)

    thread = daemon.ensure_ollama_async()  # must not raise
    thread.join(5.0)
    assert not thread.is_alive()


def test_a_hung_ollama_holding_the_port_is_restarted(monkeypatch):
    """A server that binds 11434 but never answers must be killed and replaced.

    This was the login bug: `ollama serve` exited with "address already in
    use", the warmup timed out and the console said Ollama was not running.
    """
    state = {"served": False, "killed": []}

    monkeypatch.setattr(daemon, "ollama_up",
                        lambda *a, **k: state["served"])
    monkeypatch.setattr(daemon, "_listening_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(daemon, "_process_name", lambda pid: "ollama.exe")
    monkeypatch.setattr(daemon, "_kill_pid",
                        lambda pid: state["killed"].append(pid) or True)
    monkeypatch.setattr(daemon, "_wait_port_closed", lambda *a, **k: True)
    monkeypatch.setattr(daemon, "find_ollama", lambda: "ollama.exe")
    monkeypatch.setattr(daemon, "_last_start_at", 0.0)

    class FakePopen:
        def __init__(self, *args, **kwargs):
            state["served"] = True

    monkeypatch.setattr(daemon.subprocess, "Popen", FakePopen)

    assert daemon.ensure_ollama(wait_seconds=1.0) == "started"
    assert state["killed"] == [4242]
    assert state["served"] is True


def test_a_just_started_ollama_is_not_killed(monkeypatch):
    """Ollama binds the port before /api/tags answers; that is not a hang."""
    killed = []
    monkeypatch.setattr(daemon, "ollama_up", lambda *a, **k: False)
    monkeypatch.setattr(daemon, "_listening_pid", lambda *a, **k: 5150)
    monkeypatch.setattr(daemon, "_kill_pid", lambda pid: killed.append(pid))
    monkeypatch.setattr(daemon, "_last_start_at", time.monotonic())

    assert daemon.ensure_ollama(wait_seconds=0.1) == "ollama is still starting"
    assert killed == []


def test_only_one_repair_runs_at_a_time(monkeypatch):
    monkeypatch.setattr(daemon, "ollama_up", lambda *a, **k: False)
    with daemon._ensure_lock:
        assert daemon.ensure_ollama(wait_seconds=0.1) == "already starting"


def test_port_held_by_another_program_is_left_alone(monkeypatch):
    monkeypatch.setattr(daemon, "ollama_up", lambda *a, **k: False)
    monkeypatch.setattr(daemon, "_listening_pid", lambda *a, **k: 777)
    monkeypatch.setattr(daemon, "_process_name", lambda pid: "python.exe")
    started = []
    monkeypatch.setattr(daemon.subprocess, "Popen",
                        lambda *a, **k: started.append(a))

    result = daemon.ensure_ollama(wait_seconds=0.1)

    assert "port 11434 is used by python.exe" in result
    assert started == []


def test_watchdog_restarts_ollama_after_consecutive_misses(monkeypatch):
    repairs = []
    monkeypatch.setattr(daemon, "ollama_up", lambda *a, **k: False)
    monkeypatch.setattr(daemon, "ensure_ollama",
                        lambda *a, **k: repairs.append(1) or "started")

    stop = threading.Event()
    thread = daemon.start_ollama_watchdog(interval=0.01, failures=2,
                                          stop=stop)
    deadline = time.monotonic() + 5.0
    while not repairs and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    thread.join(2.0)

    assert repairs, "watchdog should restart a server that stays down"


def test_status_repairs_are_throttled(monkeypatch):
    calls = []
    monkeypatch.setattr(daemon, "ensure_ollama_async",
                        lambda: calls.append(1))
    monkeypatch.setattr(daemon, "_last_repair", 0.0)

    assert daemon.request_ollama_repair(min_interval=60.0) is True
    assert daemon.request_ollama_repair(min_interval=60.0) is False
    assert len(calls) == 1
