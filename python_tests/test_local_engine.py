"""Tool profiles, prompt progress and request queueing of the on-device engine."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "android/local-runtime-android/src/main/python"))

from ares_local_runtime import local_engine  # noqa: E402
from ares_local_runtime.local_llama_server import LocalLlamaHttpServer  # noqa: E402


class ToolProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def apply(self, cfg, profile, local=True):
        return local_engine.apply_tool_profile(self.home, cfg, profile, local_default=local)

    def test_profile_is_written_switched_and_removed(self) -> None:
        cfg: dict = {}
        self.assertEqual(self.apply(cfg, "compact"), "applied")
        self.assertEqual(cfg["platform_toolsets"]["cli"], ["web", "memory"])
        self.assertEqual(self.apply(cfg, "chat"), "applied")
        self.assertEqual(cfg["platform_toolsets"]["cli"], [])
        self.assertEqual(self.apply(cfg, "full"), "removed")
        self.assertNotIn("platform_toolsets", cfg)

    def test_a_list_the_user_saved_is_never_touched(self) -> None:
        cfg = {"platform_toolsets": {"cli": ["file", "terminal"]}}
        self.assertEqual(self.apply(cfg, "chat"), "user")
        self.assertEqual(cfg["platform_toolsets"]["cli"], ["file", "terminal"])
        cfg = {}
        self.apply(cfg, "compact")
        cfg["platform_toolsets"]["cli"].append("file")  # edited in the app afterwards
        self.assertEqual(self.apply(cfg, "chat"), "user")
        self.assertEqual(cfg["platform_toolsets"]["cli"], ["web", "memory", "file"])

    def test_a_cloud_default_gets_the_full_tool_list_back(self) -> None:
        cfg: dict = {}
        self.apply(cfg, "compact")
        self.assertEqual(self.apply(cfg, "compact", local=False), "removed")
        self.assertNotIn("platform_toolsets", cfg)

    def test_local_defaults_respect_user_values(self) -> None:
        cfg = {"auxiliary": {"title_generation": {"model_upgrade_enabled": True}}}
        local_engine.apply_local_defaults(cfg)
        self.assertTrue(cfg["auxiliary"]["title_generation"]["model_upgrade_enabled"])

    def test_window_follows_the_profile(self) -> None:
        pick = local_engine.context_for_profile
        self.assertEqual(pick(65536, "full", supports_tools=True), 65536)
        self.assertEqual(pick(65536, "compact", supports_tools=True), 32768)
        self.assertEqual(pick(65536, "chat", supports_tools=True), 16384)
        self.assertEqual(pick(4096, "compact", supports_tools=False), 4096)

    def test_only_the_newest_state_files_stay(self) -> None:
        import os

        for i in range(5):
            p = self.home / f"prefix-{i}.state"
            p.write_bytes(b"x")
            os.utime(p, (i, i))
        local_engine.prepare_state_dir(self.home)
        self.assertEqual(sorted(p.name for p in self.home.glob("*.state")),
                         ["prefix-2.state", "prefix-3.state", "prefix-4.state"])

    def test_progress_text_reports_only_newly_read_tokens(self) -> None:
        text = local_engine.progress_text({"total": 3000, "processed": 1500, "cache": 500, "time_ms": 10000})
        self.assertIn("50%", text)
        self.assertIn("100 tok/s", text)


class SlowBackend:
    """Reads a prompt in visible steps; refuses overlapping generations like the engine."""

    def __init__(self) -> None:
        self.busy = threading.Lock()
        self.done = 0
        self.total = 0
        self.cancelled = threading.Event()

    def model_info(self):
        return {"loaded": True}

    def prefill_progress(self):
        return {"total": self.total, "processed": self.done, "cache": 0, "time_ms": 100}

    def begin_generation(self, messages_json, **_):
        if not self.busy.acquire(blocking=False):
            return {"ok": False, "error_code": "busy", "error": "busy"}
        self.cancelled.clear()
        self.total = 100
        for step in range(1, 9):
            if self.cancelled.is_set():
                self.total = 0
                self.busy.release()
                return {"ok": False, "error_code": "cancelled", "error": "cancelled"}
            time.sleep(0.2)
            self.done = step * 12
        self.total = 0
        self._steps = iter([{"ok": True, "text": "<x>", "done": False, "completion_tokens": 1, "content_delta": "Hal"},
                            {"ok": True, "text": "lo", "done": True, "completion_tokens": 2, "content_delta": "lo",
                             "parsed_content": "Hallo", "tool_calls": [], "decode_ms": 10, "finish_reason": "stop"}])
        return {"ok": True, "prompt_tokens": 100, "cached_tokens": 0, "prefill_ms": 1600}

    def next_delta(self):
        return next(self._steps)

    def end_generation(self):
        self.busy.release()
        return {"ok": True}

    def cancel(self):
        self.cancelled.set()


class ProgressAndQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = SlowBackend()
        self.server = LocalLlamaHttpServer(self.backend, model_id="m")
        self.port = self.server.start()
        self.addCleanup(self.server.stop)

    def post(self, **body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}], **body}).encode(),
            {"Authorization": f"Bearer {self.server.token}", "Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30)

    def test_stream_reports_progress_then_text_without_markup(self) -> None:
        tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {}}}}]
        with self.post(stream=True, tools=tools) as reply:
            frames = [json.loads(line[6:]) for line in reply.read().decode().splitlines()
                      if line.startswith("data: {")]
        progress = [f["prompt_progress"]["processed"] for f in frames if "prompt_progress" in f]
        self.assertGreaterEqual(len(progress), 2)
        self.assertEqual(progress, sorted(progress))
        text = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(text, "Hallo")

    def test_overlapping_request_waits_for_its_turn(self) -> None:
        answers: list[int] = []

        def run() -> None:
            with self.post() as reply:
                answers.append(reply.status)

        threads = [threading.Thread(target=run) for _ in range(2)]
        for t in threads:
            t.start()
        time.sleep(0.5)
        self.assertEqual(self.server.active_requests, 2)
        for t in threads:
            t.join()
        self.assertEqual(answers, [200, 200])
        self.assertEqual(self.server.active_requests, 0)


if __name__ == "__main__":
    unittest.main()
