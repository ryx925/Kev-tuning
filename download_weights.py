"""Restore the selected KEV weight files from a verified release archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "weights.json").read_bytes())
REPO = "ryx925/Kev-tuning"
PRESETS = {
    "main": "kev_next/export/main",
    "mid": "kev_next/export/mid",
    "tight": "kev_next/export/tight",
    "E8": "kev_next/export/E8",
    "v2": "kev_v2/run/epoch1",
    "solo": "kev_solo/export/main",
    "solo-tight": "kev_solo/export/tight",
    "solo-head": "kev_solo/export/head_main",
    "solo-head-tight": "kev_solo/export/head_tight",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, record):
    if (not path.is_file() or path.stat().st_size != record["size"]
            or digest(path) != record["sha256"]):
        raise ValueError(f"File missing or SHA-256 mismatch: {path}")


def output_path(name):
    posix = PurePosixPath(name)
    if len(posix.parts) < 3 or posix.parts[0] != "outputs" or not posix.parts[1].startswith("kev_"):
        raise ValueError(name)
    target = ROOT.joinpath(*posix.parts)
    if (not target.resolve().is_relative_to(ROOT / "outputs")
            or target.suffix not in {".safetensors", ".pt"} or target.is_symlink()):
        raise ValueError(name)
    return target


def fetch(asset, workdir, offline):
    name = asset["asset"]
    if not name.startswith("kev-") or not name.endswith(".zip") or Path(name).name != name:
        raise ValueError(name)
    if offline:
        path = offline / name
    else:
        path = workdir / name
        url = f"https://github.com/{REPO}/releases/download/{MANIFEST['tag']}/{name}"
        print(f"Downloading {name} ({asset['size']:,} bytes)", flush=True)
        with urlopen(Request(url, headers={"User-Agent": "kev-tuning"}), timeout=180) as src:
            with path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    verify(path, asset)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preset", choices=PRESETS, default="main")
    mode.add_argument("--all", action="store_true", help="Restore every saved checkpoint")
    parser.add_argument("--from-dir", type=Path, help="Use previously downloaded ZIPs")
    parser.add_argument("--verify-only", action="store_true", help="Check installed files offline")
    opts = parser.parse_args()
    if MANIFEST["repo"] != REPO:
        raise ValueError("Unexpected repository")
    prefix = f"outputs/{PRESETS[opts.preset]}/"
    total = 0
    for asset in MANIFEST["assets"]:
        pending = []
        for item in asset["files"]:
            for name in [item["path"], *item["also"]]:
                if not opts.all and not name.startswith(prefix):
                    continue
                dest = output_path(name)
                total += 1
                if opts.verify_only or dest.exists():
                    verify(dest, item)
                else:
                    pending.append((item, dest))
        if not pending:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            archive = fetch(asset, Path(tmp), opts.from_dir)
            with ZipFile(archive) as z:
                for item, dest in pending:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if z.getinfo(item["path"]).file_size != item["size"]:
                        raise ValueError(item["path"])
                    # Never unpack archive entry names directly or replace local weights.
                    with z.open(item["path"]) as src, dest.open("xb") as dst:
                        try:
                            shutil.copyfileobj(src, dst)
                            dst.close()
                            verify(dest, item)
                        except BaseException:
                            dst.close()
                            dest.unlink(missing_ok=True)
                            raise
    if not total or (not opts.all and total != 2):
        raise ValueError("Incomplete checkpoint manifest")
    print(f"Verified {total} weight files.")


if __name__ == "__main__":
    main()
