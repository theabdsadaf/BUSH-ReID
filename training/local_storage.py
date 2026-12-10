"""Local recovery I/O for the E100 trainers."""

import hashlib, os, shutil, tempfile
from pathlib import Path


def storage(output):
    def check_space():
        if shutil.disk_usage(output).free < 1024**3 + 250 * 1024**2:
            raise OSError("Insufficient free space for recovery checkpoint")

    def inventory():
        names = {p.name for p in output.iterdir()}
        if names - {"resume.pt", "best.pt", "report.json", ".lock", ".staging"}:
            raise ValueError("Use a dedicated run directory")
        return names - {".lock", ".staging"}

    def read_local(name, dest):
        shutil.copyfile(output / name, dest)

    def save_local(src, name):
        staging = output / ".staging"
        staging.mkdir(exist_ok=True)
        tmp = staging / (name + ".partial")
        try:
            with tmp.open("wb") as target, open(src, "rb") as source:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
            with tmp.open("rb") as a, open(src, "rb") as b:
                if (
                    hashlib.file_digest(a, "sha256").digest()
                    != hashlib.file_digest(b, "sha256").digest()
                ):
                    raise OSError("Checkpoint copy failed verification")
            tmp.replace(output / name)
        finally:
            tmp.unlink(missing_ok=True)

    return check_space, inventory, read_local, save_local
