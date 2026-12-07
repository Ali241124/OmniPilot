"""Voice command routing — fakes only, no microphone, no real apps."""
from pathlib import Path

from omnipilot.voice import (CommandResult, Speaker, VoiceAssistant,
                             route_command)


class FakeLaunch:
    def __init__(self, ok=True, detail="opened Chrome"):
        self.ok = ok
        self.detail = detail


def test_open_app_uses_launcher():
    seen = []
    result = route_command("open chrome",
                           launcher=lambda name: (seen.append(name) or FakeLaunch()))
    assert seen == ["chrome"]
    assert result.action == "reply"
    assert "opened Chrome" in result.reply


def test_launch_verb_variants():
    seen = []
    launcher = lambda name: (seen.append(name) or FakeLaunch(detail=f"opened {name}"))
    for phrase in ("launch notepad", "start calculator", "run spotify"):
        route_command(phrase, launcher=launcher)
    assert seen == ["notepad", "calculator", "spotify"]


def test_open_website_uses_browser():
    seen = []
    result = route_command("open example.com",
                           opener=lambda url: (seen.append(url) or FakeLaunch(detail=f"opened {url}")))
    assert seen == ["example.com"]
    assert result.action == "reply"


def test_open_folder_uses_folder_opener():
    seen = []
    result = route_command("open my downloads folder",
                           folder_opener=lambda p: (seen.append(p) or FakeLaunch(detail="opened folder")))
    assert seen and seen[0].endswith("Downloads")
    assert result.action == "reply"


def test_failed_launch_offers_the_agent():
    result = route_command("open banana studio",
                           launcher=lambda name: FakeLaunch(False, "could not find an app"))
    assert result.action == "task"


def test_document_search_speaks_the_found_files():
    class Hit:
        name = "invoice_march.docx"
        path = str(Path.home() / "Documents" / "invoice_march.docx")

    result = route_command("search my documents for invoice",
                           searcher=lambda q: [Hit(), Hit()])
    assert result.action == "reply"
    assert "invoice_march.docx" in result.reply
    assert "found 2 documents" in result.reply.lower()


def test_document_search_no_match():
    result = route_command("find the zeppelin document", searcher=lambda q: [])
    assert "couldn't find" in result.reply


def test_time_and_date_are_instant():
    from datetime import datetime
    when = datetime(2026, 12, 7, 15, 4)
    assert "3:04 PM" in route_command("what time is it", clock=lambda: when).reply
    assert "December 07" in route_command("what's the date", clock=lambda: when).reply


def test_greeting_and_stop():
    assert "listening" in route_command("hello jarvis").reply.lower()
    assert route_command("never mind").reply == "Okay."


def test_unknown_command_becomes_an_agent_task():
    assert route_command("write a poem about my day").action == "task"


# ---- wake word ---------------------------------------------------------

def test_wake_word_gates_commands():
    speaker = Speaker(enabled=False)
    assistant = VoiceAssistant(speaker=speaker, wake_words=("jarvis",),
                               require_wake=True)
    assert assistant.handle_text("what time is it").reply == ""      # ignored
    result = assistant.handle_text("jarvis what time is it")
    assert "It's" in result.reply


def test_wake_word_can_be_anywhere_in_the_sentence():
    speaker = Speaker(enabled=False)
    assistant = VoiceAssistant(speaker=speaker, wake_words=("jarvis",))
    assert "It's" in assistant.handle_text("hey jarvis, what time is it").reply


def test_agent_tasks_are_handed_off():
    speaker = Speaker(enabled=False)
    seen = []
    assistant = VoiceAssistant(speaker=speaker, wake_words=("jarvis",),
                               require_wake=True,
                               on_task=lambda text: (seen.append(text) or "Task queued."))
    result = assistant.handle_text("jarvis write a poem about my day")
    assert seen == ["write a poem about my day"]
    assert result.action == "task"
    assert result.reply == "Task queued."


def test_no_wake_mode_accepts_everything():
    speaker = Speaker(enabled=False)
    assistant = VoiceAssistant(speaker=speaker, require_wake=False)
    assert "It's" in assistant.handle_text("what time is it").reply


def test_startup_greeting_asks_for_a_task():
    speaker = Speaker(enabled=False)
    assistant = VoiceAssistant(speaker=speaker, require_wake=True)
    assistant.greet()
    assert speaker.spoken
    assert "which task" in speaker.spoken[0].lower()


def test_reply_after_greeting_needs_no_wake_word():
    speaker = Speaker(enabled=False)
    assistant = VoiceAssistant(speaker=speaker, wake_words=("jarvis",),
                               require_wake=True)
    assistant.greet()
    assert "It's" in assistant.handle_text("what time is it").reply


def test_speaker_records_spoken_replies():
    speaker = Speaker(enabled=False)
    speaker.say("Hello *world*")
    assert speaker.spoken == ["Hello world"]
