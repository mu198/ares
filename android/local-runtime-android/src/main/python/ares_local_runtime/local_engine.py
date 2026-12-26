"""Ares-owned integration between the embedded Hermes and the on-device llama.cpp engine.

Nothing here edits the pinned Hermes archive. ``install_engine_hooks`` teaches the running agent
that the loopback engine behaves like a llama-server that reports prompt progress, so a long prompt
reads as "processing prompt 34%" instead of a silent wait. ``apply_tool_profile`` keeps the tool
list small for an on-device default model, because a phone reads every tool description itself.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, MutableMapping

TOOL_PROFILES: dict[str, list[str] | None] = {
    "full": None,  # Hermes' own default tool set
    "compact": ["web", "memory"],
    "chat": [],
}
DEFAULT_TOOL_PROFILE = "compact"
_PROFILE_STATE = ".ares-tool-profile.json"
_CONTEXT_BY_PROFILE = {"compact": 32_768, "chat": 16_384}

_lock = threading.Lock()
_engine: dict[str, Any] = {"base_url": "", "n_ctx": 0, "stats": None}


def normalize_tool_profile(value: Any) -> str:
    name = str(value or "").strip().lower()
    return name if name in TOOL_PROFILES else DEFAULT_TOOL_PROFILE


def context_for_profile(n_ctx: int, profile: str, *, supports_tools: bool) -> int:
    """Smaller windows for smaller prompts: the KV cache is allocated up front."""
    if not supports_tools:
        return int(n_ctx)
    return min(int(n_ctx), _CONTEXT_BY_PROFILE.get(normalize_tool_profile(profile), int(n_ctx)))


def apply_tool_profile(home: Path | str, cfg: MutableMapping[str, Any], profile: str, *,
                       local_default: bool, map_factory=dict) -> str:
    """Apply ``profile`` to ``platform_toolsets.cli`` unless the user saved a list of their own.

    The last list written here is remembered beside the config. A saved list that differs from it is
    the user's and stays untouched. Returns ``applied``, ``removed``, ``user`` or ``unchanged``.
    """
    state_path = Path(home) / _PROFILE_STATE
    try:
        written = json.loads(state_path.read_text(encoding="utf-8")).get("toolsets")
    except (OSError, ValueError, AttributeError):
        written = None
    toolsets = cfg.get("platform_toolsets")
    current = toolsets.get("cli") if isinstance(toolsets, MutableMapping) else None
    current_list = [str(x) for x in current] if isinstance(current, list) else None
    if current is not None and (written is None or current_list is None or sorted(current_list) != sorted(written)):
        return "user"
    wanted = TOOL_PROFILES[normalize_tool_profile(profile)] if local_default else None
    if wanted is None:
        if current is None:
            return "unchanged"
        del toolsets["cli"]
        if not toolsets:
            del cfg["platform_toolsets"]
        state_path.unlink(missing_ok=True)
        return "removed"
    if not isinstance(toolsets, MutableMapping):
        toolsets = map_factory()
        cfg["platform_toolsets"] = toolsets
    toolsets["cli"] = list(wanted)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"toolsets": list(wanted)}), encoding="utf-8")
    os.replace(tmp, state_path)
    return "applied" if current_list != wanted else "unchanged"


def apply_local_defaults(cfg: MutableMapping[str, Any], *, map_factory=dict) -> None:
    """Defaults that only make sense for an on-device model; a value the user set always wins."""
    def node(parent: MutableMapping[str, Any], key: str) -> MutableMapping[str, Any]:
        child = parent.get(key)
        if not isinstance(child, MutableMapping):
            child = map_factory()
            parent[key] = child
        return child

    # A model-written chat title costs a second full generation right after the first reply.
    node(node(cfg, "auxiliary"), "title_generation").setdefault("model_upgrade_enabled", False)
    # The first-message profile offer adds ~280 tokens and derails small models.
    node(node(cfg, "onboarding"), "seen").setdefault("profile_build_offered", True)


def prepare_state_dir(root: Path | str, *, keep: int = 3) -> str:
    """App-private directory for stored prompt prefixes; only the newest few files stay."""
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    files = sorted(path.glob("prefix-*.state"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        old.unlink(missing_ok=True)
        Path(f"{old}.dft").unlink(missing_ok=True)
    for tmp in path.glob("*.tmp"):
        tmp.unlink(missing_ok=True)
    return str(path)


def set_engine(base_url: str, n_ctx: int, stats: Callable[[], dict[str, Any]] | None) -> None:
    with _lock:
        _engine.update(base_url=str(base_url or "").rstrip("/"), n_ctx=int(n_ctx or 0), stats=stats)


def is_engine_url(url: Any) -> bool:
    base = _engine["base_url"]
    return bool(base) and str(url or "").rstrip("/") == base


def progress_text(progress: dict[str, Any]) -> str:
    """One short status line: percent, tokens and reading speed."""
    def num(key: str) -> int:
        try:
            return int(progress.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    total, done, cached, ms = num("total"), num("processed"), num("cache"), num("time_ms")
    if total <= 0:
        return "⚙ waiting for the on-device model"
    text = f"⚙ reading prompt {max(0, min(100, done * 100 // total))}% · {done}/{total} tokens"
    if ms >= 500 and done > cached:
        text += f" · {(done - cached) * 1000 / ms:.0f} tok/s"
    return text


def install_engine_hooks() -> None:
    """Idempotent; safe when Hermes is restarted inside the same process."""
    import time

    from agent import chat_completion_helpers, chat_completion_local, generation_speed
    from agent.chat_completion_stream_monitor import StreamingWaitMonitor
    from hermes_platform import mobile_runtime

    if getattr(chat_completion_local, "_ares_engine_hooks", False):
        return

    streams = chat_completion_local._streams_llamacpp

    def streams_llamacpp(agent) -> bool:
        return is_engine_url(getattr(agent, "base_url", "")) or streams(agent)

    chat_completion_local._streams_llamacpp = streams_llamacpp
    chat_completion_helpers._streams_llamacpp = streams_llamacpp

    show = StreamingWaitMonitor._show_prompt_progress

    def show_prompt_progress(self, now: float) -> bool:
        state = getattr(self, "prompt_progress", None)
        diag = getattr(getattr(self, "clients", None), "diag", None)
        first_token = isinstance(diag, dict) and bool(diag.get("first_chunk_at"))
        if (not is_engine_url(getattr(self.agent, "base_url", "")) or not state
                or state["progress"] is None or first_token):
            return show(self, now)
        m = self._mon
        if now - state["t"] > 60.0 or now - m.last_load_poll < 1.0:
            return False
        m.last_load_poll = now
        m.wait_notice_started_ts = None
        m.wait_notice.reset()
        self.agent._emit_wait_notice(progress_text(state["progress"]))
        m.load_notice_shown, m.load_notice_misses, m.last_heartbeat = True, 0, now
        return True

    StreamingWaitMonitor._show_prompt_progress = show_prompt_progress

    minimum = mobile_runtime.minimum_context_length_for_runtime

    def minimum_context_length(*, default_minimum: int, is_local_endpoint: bool, has_tools: bool,
                               platform: str | None = None) -> int:
        value = minimum(default_minimum=default_minimum, is_local_endpoint=is_local_endpoint,
                        has_tools=has_tools, platform=platform)
        # The window Ares loaded was sized for the selected tool profile.
        n_ctx = _engine["n_ctx"]
        return min(value, n_ctx) if is_local_endpoint and n_ctx else value

    mobile_runtime.minimum_context_length_for_runtime = minimum_context_length

    record = generation_speed.record_response

    def record_response(agent, response, output_tokens: int):
        # Reading the prompt is shown separately; the stored rate is the writing speed.
        call = getattr(agent, "_generation_speed_call", None)
        stats = _engine["stats"]() if _engine["stats"] else {}
        decode_s = (stats.get("decode_ms") or 0) / 1000.0
        if (call is not None and is_engine_url(getattr(agent, "base_url", "")) and decode_s > 0
                and stats.get("completion_tokens") == output_tokens):
            agent._generation_speed_call = (*call[:3], decode_s)
        return record(agent, response, output_tokens)

    generation_speed.record_response = record_response
    chat_completion_local._ares_engine_hooks = True
    _engine["installed_at"] = time.time()
