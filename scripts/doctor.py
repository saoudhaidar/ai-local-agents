#!/usr/bin/env python3
import importlib.util, json, platform, shutil, sqlite3, subprocess, sys
from pathlib import Path
import httpx

def version(command, args):
    if not shutil.which(command):
        return None
    try:
        p = subprocess.run([command, *args], capture_output=True, text=True, timeout=8)
        return (p.stdout or p.stderr).strip().splitlines()[0]
    except Exception:
        return "installed; version check failed"

def main():
    report = {
        "architecture": platform.machine(), "platform": platform.platform(),
        "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
        "commands": {"ollama": version("ollama", ["--version"]),
                     "node": version("node", ["--version"]),
                     "ffmpeg": version("ffmpeg", ["-version"])},
        "modules": {name: importlib.util.find_spec(name) is not None
                    for name in ["mlx", "mlx_lm", "httpx"]},
        "ollama_health": False,
        "disk_free_gb": round(shutil.disk_usage(Path.home()).free / 1024**3, 2),
    }
    try:
        response = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2)
        report["ollama_health"] = response.is_success
        report["ollama_models"] = [m["name"] for m in response.json().get("models", [])]
    except Exception as exc:
        report["ollama_error"] = str(exc)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/doctor.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["architecture"] == "arm64" else 1

if __name__ == "__main__":
    raise SystemExit(main())
