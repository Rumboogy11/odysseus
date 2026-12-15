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
_LLAMA_HOME_DIR = Path("/app/llama-home") if Path("/app/llama-home").is_dir() else Path("/app/data/.odysseus-home")
_HOST_LLAMA_HOME = os.environ.get("LLAMA_HOME_HOST", "/mnt/P5/Programs/Linux/llama").rstrip("/")
_PRESETS_FILE = _LLAMA_HOME_DIR / "llama-router-presets.ini"
_ROUTER_HOST = "host.docker.internal"
_ROUTER_URL = "http://127.0.0.1:8000/v1"
_BRIDGE_STARTED = False


def _to_host_model_path(container_path: str) -> str:
    """Translate container /app/.cache/huggingface/... to host LLAMA_HOME/models/... path."""
    if container_path.startswith("/app/.cache/huggingface/"):
        return f"{_HOST_LLAMA_HOME}/models/{container_path[len('/app/.cache/huggingface/'):]}"
    return container_path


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


def _load_cookbook_state() -> dict:
    for sp in (Path("/app/data/cookbook_state.json"), Path("data/cookbook_state.json")):
        if sp.is_file():
            try:
                return json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def _resolve_preset_gguf(default_gguf: str, fields: dict) -> str:
    rel = str(fields.get("gguf_file") or "").strip()
    if not rel:
        return default_gguf
    # default_gguf is .../<repo>/snapshots/<sha>/...; resolve relative to snapshots/
    parts = Path(default_gguf).parts
    if "snapshots" in parts:
        idx = parts.index("snapshots")
        snap_root = Path(*parts[: idx + 1])
        cand = snap_root / rel
        if cand.is_file():
            return str(cand)
    return default_gguf


def _find_mmproj_next_to(gguf_path: str) -> str:
    snap_dir = os.path.dirname(gguf_path)
    if not snap_dir or not os.path.isdir(snap_dir):
        return ""
    for r, _, fns in os.walk(snap_dir):
        for fn in sorted(fns):
            low = fn.lower()
            if low.endswith(".gguf") and not fn.startswith("._") and "mmproj" in low:
                return os.path.join(r, fn)
    return ""


def _fields_to_ini_section(gguf_path: str, fields: dict | None) -> dict[str, str]:
    f = fields if isinstance(fields, dict) else {}
    host_gguf = _to_host_model_path(gguf_path)
    sec: dict[str, str] = {
        "model": host_gguf,
        "n-gpu-layers": str(f.get("ngl") or f.get("llama_ngl") or "99").strip() or "99",
        "ctx-size": str(f.get("ctx") or "32768").strip() or "32768",
        "flash-attn": "on" if f.get("flash_attn", True) else "auto",
    }
    kv = str(f.get("cache_type") or "").strip()
    if kv:
        sec["cache-type-k"] = kv
        sec["cache-type-v"] = kv
    ncm = str(f.get("n_cpu_moe") or "").strip()
    if ncm.isdigit() and int(ncm) > 0:
        sec["n-cpu-moe"] = ncm
    fit = str(f.get("llama_fit") or "").strip()
    if fit in ("on", "off"):
        sec["fit"] = fit
    gpus_raw = str(f.get("gpus") or f.get("gpu_id") or "").strip()
    if gpus_raw:
        gpu_devs = [f"CUDA{g.strip()}" for g in gpus_raw.split(",") if g.strip().isdigit()]
        if gpu_devs:
            sec["device"] = ",".join(gpu_devs)
    split_mode = str(f.get("llama_split_mode") or "").strip()
    if split_mode in ("none", "layer", "row", "tensor"):
        sec["split-mode"] = split_mode
    tensor_split = str(f.get("llama_tensor_split") or "").replace(" ", "")
    if tensor_split:
        sec["tensor-split"] = tensor_split
    main_gpu = str(f.get("llama_main_gpu") or "").strip()
    if main_gpu.isdigit():
        sec["main-gpu"] = main_gpu
    parallel = str(f.get("llama_parallel") or "").strip()
    if parallel.isdigit():
        sec["parallel"] = parallel
    batch = str(f.get("llama_batch_size") or "").strip()
    if batch.isdigit():
        sec["batch-size"] = batch
    ubatch = str(f.get("llama_ubatch_size") or "").strip()
    if ubatch.isdigit():
        sec["ubatch-size"] = ubatch
    if f.get("llama_speculative_mtp"):
        sec["spec-type"] = "draft-mtp"
        spec_n = str(f.get("llama_spec_tokens") or "3").strip()
        sec["spec-draft-n-max"] = spec_n if spec_n.isdigit() else "3"
    if f.get("vision"):
        mmproj = _find_mmproj_next_to(gguf_path)
        if mmproj:
            sec["mmproj"] = _to_host_model_path(mmproj)
            sec["image-max-tokens"] = "1024"
    if f.get("llama_load_mode"):
        sec["load-mode"] = str(f.get("llama_load_mode")).strip()
    elif f.get("llama_no_mmap"):
        sec["load-mode"] = "none"
    if f.get("llama_no_warmup"):
        sec["no-warmup"] = "true"
    reasoning = str(f.get("llama_reasoning") or "").strip().lower()
    if reasoning in ("on", "off", "auto"):
        sec["reasoning"] = reasoning
    return sec


def _ini_section_to_fields(sec_name: str, sec: dict[str, str], existing_fields: dict | None = None) -> dict:
    """Convert a llama-router-presets.ini section back into Cookbook preset fields."""
    f = dict(existing_fields) if isinstance(existing_fields, dict) else {}
    f.setdefault("backend", "llamacpp")

    if "n-gpu-layers" in sec:
        f["ngl"] = sec["n-gpu-layers"]
    if "ctx-size" in sec:
        f["ctx"] = sec["ctx-size"]
    if "flash-attn" in sec:
        f["flash_attn"] = sec["flash-attn"].strip().lower() in ("on", "true", "1", "yes")
    if "cache-type-k" in sec:
        f["cache_type"] = sec["cache-type-k"]
    elif "cache-type-v" in sec:
        f["cache_type"] = sec["cache-type-v"]
    if "n-cpu-moe" in sec:
        f["n_cpu_moe"] = sec["n-cpu-moe"]
    if "fit" in sec:
        f["llama_fit"] = sec["fit"]
    if "device" in sec:
        devs = [d.strip().replace("CUDA", "") for d in sec["device"].split(",") if d.strip()]
        gpus = ",".join(d for d in devs if d.isdigit())
        if gpus:
            f["gpus"] = gpus
    if "split-mode" in sec:
        f["llama_split_mode"] = sec["split-mode"]
    if "tensor-split" in sec:
        f["llama_tensor_split"] = sec["tensor-split"]
    if "main-gpu" in sec:
        f["llama_main_gpu"] = sec["main-gpu"]
    if "parallel" in sec:
        f["llama_parallel"] = sec["parallel"]
    if "batch-size" in sec:
        f["llama_batch_size"] = sec["batch-size"]
    if "ubatch-size" in sec:
        f["llama_ubatch_size"] = sec["ubatch-size"]
    if sec.get("spec-type") == "draft-mtp":
        f["llama_speculative_mtp"] = True
        if "spec-draft-n-max" in sec:
            f["llama_spec_tokens"] = sec["spec-draft-n-max"]
    if "mmproj" in sec:
        f["vision"] = True
    if "load-mode" in sec:
        lm = sec["load-mode"].strip()
        f["llama_load_mode"] = lm
        f["llama_no_mmap"] = (lm == "none")
    elif "no-mmap" in sec:
        f["llama_no_mmap"] = sec["no-mmap"].strip().lower() in ("true", "1", "yes")
    if "no-warmup" in sec:
        f["llama_no_warmup"] = sec["no-warmup"].strip().lower() in ("true", "1", "yes")
    if "reasoning" in sec:
        reasoning = sec["reasoning"].strip().lower()
        if reasoning in ("on", "off", "auto"):
            f["llama_reasoning"] = reasoning
    return f


def _cookbook_state_path_for_sync() -> Path | None:
    for sp in (Path("/app/data/cookbook_state.json"), Path("data/cookbook_state.json")):
        if sp.parent.is_dir():
            return sp
    return None


def sync_ini_to_cookbook_state(state_path: Path | None = None, presets_file: Path | None = None) -> bool:
    """If llama-router-presets.ini is newer than cookbook_state.json, propagate INI changes to cookbook_state.json.

    Returns True if cookbook_state.json was updated.
    """
    p_file = presets_file or _PRESETS_FILE
    s_path = state_path or _cookbook_state_path_for_sync()
    if not p_file.is_file() or s_path is None:
        return False

    try:
        ini_mtime = p_file.stat().st_mtime
        state_mtime = s_path.stat().st_mtime if s_path.is_file() else 0.0
    except OSError:
        return False

    if ini_mtime <= state_mtime:
        return False

    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    try:
        cfg.read(str(p_file), encoding="utf-8")
    except Exception:
        return False

    try:
        state = json.loads(s_path.read_text(encoding="utf-8")) if s_path.is_file() else {}
        if not isinstance(state, dict):
            state = {}
    except Exception:
        state = {}

    presets = state.get("presets")
    if not isinstance(presets, list):
        presets = []

    # Index existing presets by their computed preset_id
    by_id: dict[str, dict] = {}
    for p in presets:
        if not isinstance(p, dict):
            continue
        repo_id = str(p.get("model") or "").strip()
        label = str(p.get("label") or "").strip()
        name = str(p.get("name") or "").strip()
        pid = f"{repo_id}@{label}" if label else (name or repo_id)
        if pid:
            by_id[pid] = p

    updated = False
    for sec_name in cfg.sections():
        if sec_name == "*":
            continue
        sec_dict = dict(cfg[sec_name])
        if sec_name in by_id:
            p = by_id[sec_name]
            new_fields = _ini_section_to_fields(sec_name, sec_dict, p.get("fields"))
            if new_fields != p.get("fields"):
                p["fields"] = new_fields
                updated = True
        else:
            if "@" in sec_name:
                repo_id, label = sec_name.split("@", 1)
            else:
                repo_id, label = sec_name, ""
            new_preset = {
                "name": sec_name,
                "model": repo_id,
                "label": label,
                "fields": _ini_section_to_fields(sec_name, sec_dict),
            }
            presets.append(new_preset)
            by_id[sec_name] = new_preset
            updated = True

    if updated:
        state["presets"] = presets
        try:
            from core.atomic_io import atomic_write_json
            atomic_write_json(s_path, state)
        except Exception:
            try:
                s_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            except OSError as exc:
                logger.warning("Failed to write %s: %s", s_path, exc)
                return False
    return updated


def _sync_router_presets(gguf_models: dict[str, str]) -> tuple[bool, list[str]]:
    """Keep llama-router-presets.ini in sync with downloaded GGUF models and Cookbook presets.

    If llama-router-presets.ini is newer than cookbook_state.json, propagates INI
    changes to cookbook_state.json first so manual INI edits are not overwritten.
    Returns (changed, all_model_ids).
    """
    sync_ini_to_cookbook_state()
    state = _load_cookbook_state()
    by_repo = (state.get("serveState") or {}).get("_byRepo") or {}
    presets = state.get("presets") or []

    desired_sections: dict[str, dict[str, str]] = {}
    repos_with_presets: set[str] = set()

    for p in presets:
        if not isinstance(p, dict):
            continue
        fields = p.get("fields")
        if not isinstance(fields, dict):
            continue
        if (fields.get("backend") or "llamacpp") != "llamacpp":
            continue
        repo_id = str(p.get("model") or "").strip()
        if repo_id not in gguf_models:
            continue
        repos_with_presets.add(repo_id)
        label = str(p.get("label") or "").strip()
        name = str(p.get("name") or "").strip()
        preset_id = f"{repo_id}@{label}" if label else (name or repo_id)
        preset_gguf = _resolve_preset_gguf(gguf_models[repo_id], fields)
        desired_sections[preset_id] = _fields_to_ini_section(preset_gguf, fields)

    for repo_id, gguf_path in gguf_models.items():
        if repo_id in repos_with_presets:
            continue
        fields = by_repo.get(repo_id) if isinstance(by_repo.get(repo_id), dict) else None
        desired_sections[repo_id] = _fields_to_ini_section(gguf_path, fields)

    all_ids = sorted(desired_sections.keys())
    if not _PRESETS_FILE.parent.is_dir():
        return False, all_ids

    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    if _PRESETS_FILE.is_file():
        try:
            cfg.read(str(_PRESETS_FILE), encoding="utf-8")
        except Exception:
            pass

    new_cfg = configparser.ConfigParser()
    new_cfg.optionxform = str
    new_cfg["*"] = dict(cfg["*"]) if "*" in cfg else {"models-max": "1"}
    if "models-max" not in new_cfg["*"]:
        new_cfg["*"]["models-max"] = "1"
    for sec_name in all_ids:
        new_cfg[sec_name] = desired_sections[sec_name]

    changed = (
        list(cfg.sections()) != list(new_cfg.sections())
        or any(dict(cfg[s]) != dict(new_cfg[s]) for s in new_cfg.sections())
    )
    if changed:
        try:
            with open(_PRESETS_FILE, "w", encoding="utf-8") as f:
                new_cfg.write(f)
        except OSError as exc:
            logger.warning("Failed to write %s: %s", _PRESETS_FILE, exc)
            return False, all_ids
        if _port_open(_ROUTER_HOST, 8000):
            def _reload():
                try:
                    req = urllib.request.Request(f"http://{_ROUTER_HOST}:8000/models/reload", method="POST", data=b"")
                    urllib.request.urlopen(req, timeout=3).read()
                except Exception:
                    pass
            threading.Thread(target=_reload, daemon=True).start()
    return changed, all_ids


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


def _ensure_loopback_bridge() -> None:
    """Forward container 127.0.0.1:8000 -> host.docker.internal:8000 when running in bridge mode."""
    global _BRIDGE_STARTED
    if _BRIDGE_STARTED or _port_open("127.0.0.1", 8000, timeout=0.1):
        return
    if not _port_open(_ROUTER_HOST, 8000, timeout=0.25):
        return
    with _START_LOCK:
        if _BRIDGE_STARTED or _port_open("127.0.0.1", 8000, timeout=0.1):
            return
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 8000))
            srv.listen(64)
        except OSError:
            return
        _BRIDGE_STARTED = True

        def _pipe(src: socket.socket, dst: socket.socket) -> None:
            try:
                while True:
                    data = src.recv(65536)
                    if not data:
                        break
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        def _accept_loop() -> None:
            while True:
                try:
                    client, _ = srv.accept()
                    remote = socket.create_connection((_ROUTER_HOST, 8000), timeout=5.0)
                    remote.settimeout(None)
                    threading.Thread(target=_pipe, args=(client, remote), daemon=True).start()
                    threading.Thread(target=_pipe, args=(remote, client), daemon=True).start()
                except OSError:
                    break

        threading.Thread(target=_accept_loop, daemon=True).start()


def sync_local_gguf_models(db) -> bool:
    """Sync downloaded local GGUF models into the persistent :8000 endpoint and router INI.

    Returns True if the database endpoint rows were modified.
    """
    from core.database import ModelEndpoint
    import datetime
    _now = lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    import uuid

    _ensure_loopback_bridge()
    gguf_models = _scan_local_gguf_models()
    _, desired = _sync_router_presets(gguf_models)

    desired_json = json.dumps(desired)

    ep = (
        db.query(ModelEndpoint)
        .filter(
            ModelEndpoint.base_url.in_([_ROUTER_URL, "http://host.docker.internal:8000/v1"]),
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
            created_at=_now(),
            updated_at=_now(),
        )
        db.add(ep)
        db.commit()
        return True

    if ep.base_url != _ROUTER_URL or ep.cached_models != desired_json or ep.pinned_models != desired_json:
        ep.base_url = _ROUTER_URL
        ep.cached_models = desired_json
        ep.pinned_models = desired_json
        ep.updated_at = _now()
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
    return host in ("host.docker.internal", "127.0.0.1", "localhost", "0.0.0.0") and port == 8000


def _port_open(host: str = _ROUTER_HOST, port: int = 8000, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _health_ok(timeout: float = 1.0) -> bool:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://{_ROUTER_HOST}:8000{path}", timeout=timeout) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            continue
    return False


def ensure_llama_router_running(base_url: str, *, wait_ready: bool = False, timeout: float = 10.0) -> bool:
    """Check that the host llama-server router on :8000 is reachable (runs natively on host)."""
    if not _is_local_router_url(base_url):
        return False
    _ensure_loopback_bridge()
    if _port_open(_ROUTER_HOST, 8000):
        return True
    if not wait_ready:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _health_ok(timeout=1.0):
            return True
        time.sleep(0.5)
    return _port_open(_ROUTER_HOST, 8000)


def unload_llama_router_model(base_url: str, model: str) -> None:
    """Unload `model` from the host llama-server router immediately after a response completes."""
    if not model or not _is_local_router_url(base_url):
        return
    if not _port_open(_ROUTER_HOST, 8000):
        return

    def _do_unload():
        try:
            body = json.dumps({"model": model}).encode("utf-8")
            req = urllib.request.Request(
                f"http://{_ROUTER_HOST}:8000/models/unload",
                method="POST",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=30).read()
            logger.info("Unloaded llama-server router model: %s", model)
        except Exception as exc:
            logger.warning("llama-server router unload failed for %s: %s", model, exc)

    threading.Thread(target=_do_unload, daemon=True).start()
