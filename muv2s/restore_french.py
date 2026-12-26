"""Verify and reassemble the French release files from a repository checkout."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile


CHECKSUMS = Path(__file__).resolve().parents[1] / "evidence" / "FRENCH_SHA256SUMS"


def verify(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def restore(path: Path, expected: str) -> None:
    if path.is_file() or not path.name.endswith(".encoder.safetensors"):
        verify(path, expected)
        return

    parts = [path.with_name(f"{path.name}.{i:03d}") for i in range(1, 22)]
    missing = [p.name for p in parts if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing: " + ", ".join(missing))

    # Keep the output separate until its digest matches the original tensor file.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        joined = Path(tmp) / path.name
        with joined.open("wb") as stream:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, stream, length=4 << 20)
        verify(joined, expected)
        path.hardlink_to(joined)


def main() -> None:
    files = [line.split() for line in CHECKSUMS.read_text().splitlines() if line.strip()]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", choices=sorted({name.split(".")[0] for _, name in files}))
    args = parser.parse_args()
    for digest, name in files:
        if args.prefix is None or name.startswith(args.prefix + "."):
            restore(args.directory / name, digest)
            print(f"{name}: SHA-256 OK")


if __name__ == "__main__":
    main()
