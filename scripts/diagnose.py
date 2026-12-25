"""Non-rendering diagnostics for an AI Media Lab V2 checkout.

Run from any directory:
    python scripts/diagnose.py
This script never opens footage, starts FFmpeg rendering, installs packages, or contacts the network.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ERRORS: list[str] = []
WARNINGS: list[str] = []
CHECKS: list[tuple[str, str]] = []


def report(label: str, status: str, detail: str = "") -> None:
    CHECKS.append((label, status))
    print(f"[{status}] {label}" + (f": {detail}" if detail else ""))


def fail(label: str, detail: str) -> None:
    ERRORS.append(f"{label}: {detail}")
    report(label, "FAIL", detail)


def warn(label: str, detail: str) -> None:
    WARNINGS.append(f"{label}: {detail}")
    report(label, "WARN", detail)


def check(label: str, fn) -> None:
    try:
        detail = fn()
        report(label, "PASS", str(detail) if detail else "")
    except Exception as exc:
        fail(label, f"{type(exc).__name__}: {exc}")


def parse_toml(path: Path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    print("AI MEDIA LAB V2 — NON-RENDERING DIAGNOSTICS")
    print(f"Root: {ROOT}")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")

    if sys.version_info < (3, 11):
        fail("Python version", "Python 3.11+ required (tomllib)")
    else:
        report("Python version", "PASS", "3.11+")

    for rel in ("AGENTS.md", "README.md", "ROADMAP.md", "engine/config.toml",
                ".codex/config.toml", "engine/graph.py", "engine/keys.py",
                "engine/safe.py", "engine/safe_worker.py", "engine/win_guard.py",
                "effects/__init__.py", "tests/test_core.py", "requirements-core.txt"):
        check(f"Required file {rel}", lambda rel=rel: (ROOT / rel).is_file() or
              (_ for _ in ()).throw(FileNotFoundError(rel)))

    def config_check():
        cfg = parse_toml(ROOT / "engine/config.toml")
        safe = cfg["safe_mode"]
        if not safe["enabled"] or not safe["fail_closed"]:
            raise ValueError("safe mode must remain enabled and fail-closed")
        if cfg["compute"]["device"] != "cpu" or cfg["compute"]["gpu"]:
            raise ValueError("V2 default policy must remain CPU-only")
        if cfg["ffmpeg"]["hwaccel"] != "none":
            raise ValueError("hardware acceleration must remain disabled")
        if safe["max_concurrent_processing_processes"] != 1:
            raise ValueError("only one processing process is allowed")
        return "CPU-only; one process; explicit per-render approval"
    check("Safe-render policy", config_check)

    def agents_check():
        cfg = parse_toml(ROOT / ".codex/config.toml")
        agents = cfg["agents"]
        missing = []
        for role, item in agents.items():
            if not isinstance(item, dict) or "config_file" not in item:
                continue
            p = ROOT / ".codex" / item["config_file"]
            if not p.is_file():
                missing.append(f"{role} -> {p.relative_to(ROOT)}")
            else:
                agent_cfg = parse_toml(p)
                if "developer_instructions" not in agent_cfg:
                    missing.append(f"{role}: developer_instructions missing")
        if missing:
            raise FileNotFoundError("; ".join(missing))
        return f"{sum(isinstance(v, dict) for v in agents.values())} agent definitions"
    check("Codex agent configs", agents_check)

    def json_check():
        paths = sorted(ROOT.rglob("*.json"))
        bad = []
        for path in paths:
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                bad.append(f"{path.relative_to(ROOT)}: {exc}")
        if bad:
            raise ValueError("; ".join(bad))
        return f"{len(paths)} JSON files valid"
    check("JSON syntax", json_check)

    def python_syntax():
        paths = sorted(ROOT.rglob("*.py"))
        bad = []
        for path in paths:
            if any(part in {".venv", "venv", "__pycache__"} for part in path.parts):
                continue
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except Exception as exc:
                bad.append(f"{path.relative_to(ROOT)}: {exc}")
        if bad:
            raise SyntaxError("; ".join(bad))
        return f"{len(paths)} Python files parsed; no code executed"
    check("Python syntax", python_syntax)

    def numpy_check():
        if importlib.util.find_spec("numpy") is None:
            raise ModuleNotFoundError("NumPy missing; install requirements-core.txt in the project venv")
        import numpy as np
        return f"NumPy {np.__version__}"
    check("NumPy", numpy_check)

    def effect_check():
        effects_dir = ROOT / "effects"
        registered = set()
        for path in effects_dir.glob("*.py"):
            if path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "register":
                    if node.args and isinstance(node.args[0], ast.Constant):
                        registered.add(node.args[0].value)
        presets = json.loads((ROOT / "projects/vfx03/presets.json").read_text(encoding="utf-8"))
        used = {node["effect"] for preset in presets.values() for node in preset.get("nodes", [])}
        missing = sorted(used - registered)
        if missing:
            raise ValueError(f"presets refer to unregistered effects: {missing}")
        return f"{len(registered)} registered effects; VFX03 presets reference available effects"
    check("Effect registry vs presets", effect_check)

    def project_deps():
        required = ("projects/action01/action.json", "projects/action01/revision.json",
                    "projects/action01/revision.py", "projects/vfx03/presets.json",
                    "projects/vfx03/registry.json", "projects/vfx03/schema.py")
        missing = [p for p in required if not (ROOT / p).is_file()]
        if missing:
            raise FileNotFoundError(", ".join(missing))
        return "Action01 and VFX03 runtime files present"
    check("Experiment dependencies", project_deps)

    for tool in ("ffmpeg", "ffprobe", "git"):
        path = shutil.which(tool)
        if not path:
            warn(f"{tool} executable", "not found on PATH; media workflows unavailable")
            continue
        if tool in ("ffmpeg", "ffprobe"):
            try:
                result = subprocess.run([path, "-version"], capture_output=True, text=True,
                                        timeout=5, check=False)
                first = (result.stdout or result.stderr).splitlines()[0]
                if result.returncode:
                    raise RuntimeError(first)
                report(f"{tool} executable", "PASS", first[:140])
            except Exception as exc:
                fail(f"{tool} executable", str(exc))
        else:
            report("git executable", "PASS", path)

    if os.name != "nt":
        warn("Safe renderer platform", "Windows-only; engine/safe.py was not imported or executed")
    else:
        report("Safe renderer platform", "PASS", "Windows; runtime tests may be run separately")

    print("\nSUMMARY")
    print(f"Checks: {len(CHECKS)} | Failures: {len(ERRORS)} | Warnings: {len(WARNINGS)}")
    if ERRORS:
        print("\nFailures:")
        for item in ERRORS:
            print(" - " + item)
    if WARNINGS:
        print("\nWarnings:")
        for item in WARNINGS:
            print(" - " + item)
    print("\nNo footage was opened. No render was started. No package was installed.")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    raise SystemExit(main())
