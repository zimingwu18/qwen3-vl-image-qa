"""Check the explicit public file inventory and optionally write a source ZIP."""

import argparse
import re
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs/release-files.txt"
PACKAGE = "qwen3-vl-image-qa-v0.1.1"
PUBLIC_DIRS = {".github", "docs", "evidence_vl", "examples", "output", "reports", "results", "scripts", "tests"}
EXTENSIONS = {".json", ".md", ".pdf", ".png", ".py", ".sh", ".txt", ".yml"}
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_[A-Za-z0-9]{30,}|"
                    rb"github_pat_[A-Za-z0-9_]{40,}|hf_[A-Za-z0-9]{25,}|AKIA[A-Z0-9]{16})\b")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def public_inventory():
    names = INVENTORY.read_text(encoding="utf-8").splitlines()
    if names != sorted(set(names)):
        raise ValueError("Release paths must be unique and sorted")
    for name in names:
        path = PurePosixPath(name)
        file = ROOT / path
        if (path.as_posix() != name or path.is_absolute() or ".." in path.parts or "\\" in name
                or not file.is_file() or not file.resolve().is_relative_to(ROOT)
                or file.is_symlink() or file.stat().st_size > 3_000_000):
            raise ValueError(f"Invalid release path: {name}")
        if len(path.parts) > 1 and path.parts[0] not in PUBLIC_DIRS:
            raise ValueError(f"Unexpected release directory: {name}")
        if path.suffix not in EXTENSIONS and name not in {"LICENSE", ".gitignore", ".gitattributes"}:
            raise ValueError(f"Unexpected release file type: {name}")
        if path.suffix == ".png":
            with Image.open(file) as figure:
                figure.verify()
        elif path.suffix == ".pdf":
            if not file.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Unreadable PDF: {name}")
        elif SECRET.search(file.read_bytes()):
            raise ValueError(f"Credential-shaped content in {name}")
        if path.suffix == ".md":
            for target in LINK.findall(file.read_text(encoding="utf-8")):
                target = target.split("#", 1)[0]
                if target and "://" not in target:
                    resolved = (file.parent / target).resolve()
                    if not resolved.is_relative_to(ROOT) or resolved.relative_to(ROOT).as_posix() not in names:
                        raise ValueError(f"Link outside release inventory: {name} → {target}")
    return names


def write_bundle(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        for name in names:
            entry = ZipInfo(f"{PACKAGE}/{name}")
            permission = 0o755 if name.endswith(".sh") else 0o644
            entry.create_system = 3
            entry.external_attr = (0o100000 | permission) << 16
            archive.writestr(entry, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as archive:
        if archive.namelist() != [f"{PACKAGE}/{name}" for name in names] or archive.testzip() is not None:
            raise ValueError("Archive verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    names = public_inventory()
    print(f"Verified {len(names)} public files, local links and figures")
    if args.zip:
        write_bundle(args.zip, names)
        print(f"Verified ZIP: {args.zip.as_posix()}")


if __name__ == "__main__":
    main()
