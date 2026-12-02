"""Auto-start the local llama-server router when a llama.cpp model is selected or used."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
import configparser
import json

logger = logging.getLogger(__name__)

_START_LOCK = threading.Lock()
_ROUTER_SESSION = "router-8000"
_LLAMA_BIN = Path("/app/data/.odysseus-home/bin/llama-server")
_PRESETS_FILE = Path("/app/data/.odysseus-home/llama-router-presets.ini")
_ROUTER_URL = "http://127.0.0.1:8000/v1"


def _scan_local_gguf_models() -> dict[str, str]:
    """Return {repo_id: gguf_file_path} for all complete GGUF models in local HF caches."""
    found: dict[str, str] = {}
    roots = [
        os.environ.get("HUGGINGFACE_HUB_CACHE", ""),
        os.path.join(os.environ.get("HF_HOME", ""), "hub") if os.environ.get("HF_HOME") else "",
        os.path.expanduser("~/.cache/huggingface/hub"),
        "/app/.cache/huggingface/hub",
    ]
    seen_roots: set[str] = set()
    for root in roots:
        if not root or root in seen_roots or not os.path.isdir(root):
            continue
        seen_roots.add(root)
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for entry in entries:
            if not entry.startswith("models--"):
                continue
            repo_id = entry[len("models--"):].replace("--", "/")
            if repo_id in found:
                continue
            model_dir = os.path.join(root, entry)
            blobs_dir = os.path.join(model_dir, "blobs")
            has_incomplete = False
            if os.path.isdir(blobs_dir):
                try:
                    has_incomplete = any(f.endswith(".incomplete") for f in os.listdir(blobs_dir))
                except OSError:
                    pass
            if has_incomplete:
                continue
            snap_dir = os.path.join(model_dir, "snapshots")
            if not os.path.isdir(snap_dir):
                continue
            gguf_path = ""
            for sd in sorted(os.listdir(snap_dir)):
                sf = os.path.join(snap_dir, sd)
                if not os.path.isdir(sf):
                    continue
                for r, _, fns in os.walk(sf):
                    for fn in sorted(fns):
                        low = fn.lower()
                        if low.endswith(".gguf") and not fn.startswith("._") and "mmproj" not in low:
                            gguf_path = os.path.join(r, fn)
                            break
                    if gguf_path:
                        break
                if gguf_path:
                    break
            if gguf_path:
                found[repo_id] = gguf_path
    return found


def _sync_router_presets(gguf_models: dict[str, str]) -> bool:
    """Keep llama-router-presets.ini in sync with downloaded GGUF models. Returns True if changed."""
    if not _PRESETS_FILE.parent.is_dir():
        return False
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    if _PRESETS_FILE.is_file():
        try:
            cfg.read(str(_PRESETS_FILE), encoding="utf-8")
        except Exception:
            pass
    changed = False
    if "*" not in cfg:
        cfg["*"] = {"models-max": "1"}
        changed = True
    for section in list(cfg.sections()):
        if section == "*":
            continue
        if section not in gguf_models:
            cfg.remove_section(section)
            changed = True
    for repo_id, gguf_path in gguf_models.items():
        if repo_id not in cfg:
            cfg[repo_id] = {
                "model": gguf_path,
                "n-gpu-layers": "99",
                "ctx-size": "32768",
                "flash-attn": "on",
                "cache-type-k": "q8_0",
                "cache-type-v": "q8_0",
                "split-mode": "layer",
                "tensor-split": "0.76,0.24",
                "main-gpu": "0",
                "parallel": "1",
            }
            changed = True
    if changed:
        try:
            with open(_PRESETS_FILE, "w", encoding="utf-8") as f:
                cfg.write(f)
        except OSError as exc:
            logger.warning("Failed to write %s: %s", _PRESETS_FILE, exc)
            return False
        if _port_open():
            def _reload():
                try:
                    req = urllib.request.Request("http://127.0.0.1:8000/models/reload", method="POST", data=b"")
                    urllib.request.urlopen(req, timeout=3).read()
                except Exception:
                    pass
            threading.Thread(target=_reload, daemon=True).start()
    return changed


def _cookbook_state_ctx(model: str) -> int | None:
    """Read the saved llama.cpp `ctx` for `model` from cookbook_state.json if present."""
    if not model:
        return None
    state_paths = [
        Path("/app/data/cookbook_state.json"),
        Path("data/cookbook_state.json"),
    ]
    for sp in state_paths:
        if not sp.is_file():
            continue
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            by_repo = (data.get("serveState") or {}).get("_byRepo") or {}
            entry = by_repo.get(model)
            if not isinstance(entry, dict):
                short = model.split("/")[-1]
                for k, v in by_repo.items():
                    if k.split("/")[-1] == short and isinstance(v, dict):
                        entry = v
                        break
            if isinstance(entry, dict) and (entry.get("backend") in (None, "", "llamacpp")):
                raw = entry.get("ctx")
                if raw is not None and str(raw).strip().isdigit():
                    val = int(str(raw).strip())
                    if val > 0:
                        return val
        except Exception:
            continue
    return None


def get_llama_router_ctx_size(endpoint_url: str, model: str) -> int | None:
    """Return the ctx-size configured for `model` in llama-router-presets.ini or cookbook_state.json."""
    if not model:
        return None
    if _is_local_router_url(endpoint_url) and _PRESETS_FILE.is_file():
        try:
            cfg = configparser.ConfigParser()
            cfg.optionxform = str
            cfg.read(str(_PRESETS_FILE), encoding="utf-8")
            section = model if model in cfg else None
            if section is None:
                short = model.split("/")[-1]
                for s in cfg.sections():
                    if s != "*" and s.split("/")[-1] == short:
                        section = s
                        break
            if section and "ctx-size" in cfg[section]:
                val = int(str(cfg[section]["ctx-size"]).strip())
                if val > 0:
                    return val
            if "*" in cfg and "ctx-size" in cfg["*"]:
                val = int(str(cfg["*"]["ctx-size"]).strip())
                if val > 0:
                    return val
        except Exception:
            pass
    if _is_local_router_url(endpoint_url):
        return _cookbook_state_ctx(model)
    return None


def sync_local_gguf_models(db) -> bool:
    """Sync downloaded local GGUF models into the persistent :8000 endpoint and router INI.

    Returns True if the database endpoint rows were modified.
    """
    from src.db import ModelEndpoint
    from src.time_utils import utcnow_naive
    import uuid

    gguf_models = _scan_local_gguf_models()
    _sync_router_presets(gguf_models)

    desired = sorted(gguf_models.keys())
    desired_json = json.dumps(desired)

    ep = (
        db.query(ModelEndpoint)
        .filter(
            ModelEndpoint.base_url == _ROUTER_URL,
            ModelEndpoint.cookbook_serve_session_id == None,
        )
        .first()
    )
    if ep is None:
        if not desired:
            return False
        ep = ModelEndpoint(
            id=uuid.uuid4().hex[:8],
            name="llama-server (8000)",
            base_url=_ROUTER_URL,
            is_enabled=True,
            cached_models=desired_json,
            pinned_models=desired_json,
            model_type="llm",
            endpoint_kind="openai",
            supports_tools=True,
            created_at=utcnow_naive(),
            updated_at=utcnow_naive(),
        )
        db.add(ep)
        db.commit()
        return True

    if ep.cached_models != desired_json or ep.pinned_models != desired_json:
        ep.cached_models = desired_json
        ep.pinned_models = desired_json
        ep.updated_at = utcnow_naive()
        db.commit()
        return True
    return False


def _is_local_router_url(base_url: str) -> bool:
    if not base_url:
        return False
    try:
        parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host in ("127.0.0.1", "localhost", "0.0.0.0") and port == 8000


def _port_open(host: str = "127.0.0.1", port: int = 8000, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _health_ok(timeout: float = 1.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:8000{path}", timeout=timeout) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def ensure_llama_router_running(base_url: str, *, wait_ready: bool = False, timeout: float = 60.0) -> bool:
    """Start llama-server in router mode on :8000 if `base_url` targets it and it is not running."""
    if not _is_local_router_url(base_url):
        return False
    if not _LLAMA_BIN.is_file() or not _PRESETS_FILE.is_file():
        return False

    if not _port_open():
        with _START_LOCK:
            if not _port_open():
                cmd = (
                    f"CUDA_VISIBLE_DEVICES=0,1 {str(_LLAMA_BIN)} "
                    f"--models-preset {str(_PRESETS_FILE)} "
                    "--models-max 1 --host 0.0.0.0 --port 8000"
                )
                try:
                    has_sess = subprocess.run(
                        ["tmux", "has-session", "-t", _ROUTER_SESSION],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=3,
                    )
                    if has_sess.returncode != 0:
                        logger.info("Auto-starting llama-server router on :8000")
                        subprocess.run(
                            ["tmux", "new-session", "-d", "-s", _ROUTER_SESSION, "bash", "-lc", cmd],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            env={**os.environ, "HOME": "/app/data/.odysseus-home"},
                        )
                except Exception as exc:
                    logger.warning("Failed to auto-start llama-server router: %s", exc)
                    return False

    if not wait_ready:
        return True

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _health_ok(timeout=1.0):
            return True
        time.sleep(0.5)
    return _port_open()


def unload_llama_router_model(base_url: str, model: str) -> None:
    """Unload `model` from the local llama-server router immediately after a response completes."""
    if not model or not _is_local_router_url(base_url):
        return
    if not _port_open():
        return

    def _do_unload():
        try:
            body = json.dumps({"model": model}).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8000/models/unload",
                method="POST",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5).read()
            logger.info("Unloaded llama-server router model: %s", model)
        except Exception as exc:
            logger.debug("llama-server router unload skipped/failed for %s: %s", model, exc)

    threading.Thread(target=_do_unload, daemon=True).start()
