"""Build from a tagged checkout plus the approved local experiment, or verify a fresh extraction."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parent
VERSION = "v1.0"
RESULTS = "artifacts/final/"
REPORT = {
    "counterexample.png", "coverage.csv", "daily.csv", "daily.png", "energy.csv", "example.json",
    "final.json", "horizons.csv", "journal.csv", "mae.png", "model/manifest.json", "model/mlp.joblib",
    "origin_mae.csv", "peak-day.png", "plans.csv", "power.csv", "scores.json", "summary.csv",
}
EXTRA = {"protocol.json", "repeat.json", "analysis.md", "INDEX.md",
         "screens/day.jpg", "screens/errors.jpg", "screens/overview.jpg"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=BASE)


def require(ok, name):
    if not ok:
        raise SystemExit(f"Проверка не пройдена: {name}")


def check(read):
    info = json.loads(read("BUILD.json"))
    require(info["tag"] == VERSION, "тег")
    for name, expected in info["sha256"].items():
        require(sha(read(name)) == expected, name)
    print(VERSION, info["commit"], "Файлов проверено:", len(info["sha256"]))


def build():
    ref = git("rev-parse", VERSION + "^{commit}").decode().strip()
    tree = git("rev-parse", ref + "^{tree}").decode().strip()
    require(ref == git("rev-parse", "HEAD").decode().strip(), "HEAD")
    data = {}
    for name in git("ls-tree", "-rz", "--name-only", ref).decode().split("\0"):
        if not name:
            continue
        content = git("show", ref + ":" + name)
        if name.endswith((".py", ".cmd", ".json", ".txt", ".sql", ".toml", ".md")):
            disk = (BASE / name).read_bytes()
            require(disk.replace(b"\r\n", b"\n") == content, name)
            content = disk  # Preserve the line endings recorded by the Windows experiment.
        data[name] = content
    for name in sorted(REPORT | EXTRA):
        data[RESULTS + name] = (BASE / RESULTS / name).read_bytes()
    original = json.loads(data[RESULTS + "protocol.json"])
    repeat = json.loads(data[RESULTS + "repeat.json"])
    require(repeat["identical"] and repeat["original_protocol_sha256"] == sha(data[RESULTS + "protocol.json"]),
            "repeat.json")
    require(set(original["sha256"]) == REPORT and repeat["sha256"] == original["sha256"], "ПО-08")
    for name, expected in original["sha256"].items():
        require(sha(data[RESULTS + name]) == expected, name)
    cfg = json.loads(data["config/final.json"])
    require(data["config/final.json"] == data[RESULTS + "final.json"], "config/final.json")
    raw = "data/raw/OS Edam.parquet"
    data[raw] = (BASE / raw).read_bytes()
    require(sha(data[raw]) == cfg["data_sha256"], raw)
    require(sha(data[RESULTS + "model/mlp.joblib"]) == cfg["model_sha256"], "MLP")
    for name in ("manifest.json", "mlp.joblib"):
        data["artifacts/models/" + name] = data[RESULTS + "model/" + name]
    info = dict(tag=VERSION, commit=ref, tree=tree, credit="Liander 2025", revision=cfg["revision"],
                sha256={name: sha(b) for name, b in sorted(data.items())})
    data["BUILD.json"] = json.dumps(info, indent=2, ensure_ascii=False).encode()
    dist = BASE.parent / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / "program-release.zip"
    with TemporaryDirectory(dir=dist) as temp:
        candidate = Path(temp) / target.name
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED) as out:
            for name, content in sorted(data.items()):
                out.writestr(name, content)
        with ZipFile(candidate) as archive:
            check(archive.read)
        os.replace(candidate, target)
    print(target, sha(target.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build", action="store_true")
    actions.add_argument("--check", action="store_true")
    if parser.parse_args().build:
        build()
    else:
        check(lambda name: (BASE / name).read_bytes())
