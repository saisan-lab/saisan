"""主張と実装を読み、突き合わせる台。"""
from __future__ import annotations

import importlib.util
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_claim(path: Path) -> dict:
    claim = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    claim["_path"] = str(path)
    prob = claim["problem"]
    if "components_file" in prob:
        data = json.loads((ROOT / prob["components_file"]).read_text(encoding="utf-8"))
        prob.setdefault("q", data["q"])
        prob.setdefault("d", data["d"])
        prob["components"] = data["components"]
    return claim


def all_claims() -> list[dict]:
    return [load_claim(p) for p in sorted((ROOT / "claims").glob("*.toml"))]


def load_impl(name: str):
    path = ROOT / "impls" / name / "solve.py"
    spec = importlib.util.spec_from_file_location(f"saisan_impl_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def all_impls() -> list[str]:
    return sorted(p.name for p in (ROOT / "impls").iterdir()
                  if (p / "solve.py").exists())


def check_against_claim(claim: dict, result: dict) -> list[str]:
    """主張に書いてある値と食いちがう所を返す。"""
    bad = []
    for key, want in claim.get("expect", {}).items():
        if key not in result:
            bad.append(f"{key}: 実装が出していない")
            continue
        got = result[key]
        if isinstance(want, list):
            want = [list(x) for x in want]
            got = [list(x) for x in got]
        if got != want:
            bad.append(f"{key}: 主張 {want} / 実装 {got}")
    return bad


def check_between_impls(results: dict[str, dict]) -> list[str]:
    """実装どうしで食いちがう所を返す。ここが赤なら、どちらかが間違っている。"""
    bad = []
    names = list(results)
    if len(names) < 2:
        return bad
    base = names[0]
    for key in results[base]:
        for other in names[1:]:
            if key not in results[other]:
                continue
            a, b = results[base][key], results[other][key]
            if isinstance(a, list):
                a, b = [list(x) for x in a], [list(x) for x in b]
            if a != b:
                bad.append(f"{key}: {base}={a} / {other}={b}")
    return bad
