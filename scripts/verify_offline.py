#!/usr/bin/env python3
import json, re
from pathlib import Path
from urllib.parse import urlparse
import yaml

def main():
    cfg = Path("config/models.yaml")
    if not cfg.exists():
        cfg = Path("config/models.example.yaml")
    config = yaml.safe_load(cfg.read_text())
    providers = []
    for name, item in config.get("providers", {}).items():
        host = urlparse(item.get("endpoint", "")).hostname
        providers.append({"provider": name, "endpoint": item.get("endpoint"),
                          "loopback": host in {"127.0.0.1", "localhost", "::1"}})
    patterns = [r"api\.openai\.com", r"api\.anthropic\.com",
                r"generativelanguage\.googleapis\.com"]
    matches = []
    for path in Path("src").rglob("*.py"):
        source = path.read_text(errors="ignore")
        for pattern in patterns:
            if re.search(pattern, source, re.I):
                matches.append({"file": str(path), "pattern": pattern})
    report = {"configured_endpoints_loopback": all(p["loopback"] for p in providers),
              "providers": providers, "known_cloud_host_matches": matches,
              "limitation": "Static guardrail, not a formal network-isolation proof."}
    print(json.dumps(report, indent=2))
    return 0 if report["configured_endpoints_loopback"] and not matches else 1

if __name__ == "__main__":
    raise SystemExit(main())
