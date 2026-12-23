"""Build a local linux/amd64 OCI image from relocatable CPython and static BusyBox."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from pathlib import Path

STATIC_LDD_OUTPUT = {"not a dynamic executable", "statically linked"}


def ldd(executable):
    env = dict(os.environ, LC_ALL="C")
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"):
        env.pop(name, None)
    return subprocess.run(["ldd", executable], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def check_busybox(busybox):
    if not busybox.is_file() or not os.access(busybox, os.X_OK):
        raise RuntimeError(f"--busybox needs a local executable BusyBox file, got {str(busybox)!r}.")
    with busybox.open("rb") as binary:
        # ELF64, little-endian, x86-64.
        header = binary.read(20)
    if (header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00"
            or ldd(busybox.resolve()).stdout.strip() not in STATIC_LDD_OUTPUT):
        raise RuntimeError(f"--busybox needs a statically linked Linux x86-64 BusyBox: {busybox}")


def linked_libraries(executable):
    result = ldd(executable)
    output = result.stdout
    if output.strip() in STATIC_LDD_OUTPUT:
        return []
    if result.returncode:
        raise RuntimeError(f"ldd could not inspect {executable}: {output.strip()}")
    libraries = []
    for line in output.splitlines():
        if "=> not found" in line:
            raise RuntimeError(f"{executable}: {line.strip()}")
        path, _, _ = line.rsplit("=>", 1)[-1].strip().partition(" (")
        if path.startswith("/"):
            libraries.append(Path(os.path.normpath(path)))
    return libraries


def add_libraries(root, prefix, executable, staged):
    libraries = linked_libraries(executable)
    shared_python = {library for library in libraries if library.match("libpython*.so*")}
    message = ("CPython's shared libpython must resolve from the relocated lib directory. "
               "Use a relocatable python-build-standalone (for example uv-managed CPython) "
               "or CPython without a shared libpython dependency.")
    if any(library.parent != prefix / "lib" for library in shared_python):
        raise RuntimeError(message)
    for library in libraries:
        if library.is_relative_to(prefix):
            destination = root / "usr/local" / library.relative_to(prefix)
        else:
            destination = root / library.relative_to("/")
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(library, destination)
    if shared_python:
        try:
            resolved = linked_libraries(staged)
        except RuntimeError as error:
            raise RuntimeError(message) from error
        if any(root / "usr/local/lib" / library.name not in resolved for library in shared_python):
            raise RuntimeError(message)


def normalized(entry):
    entry.uid = entry.gid = entry.mtime = 0
    entry.uname = entry.gname = ""
    return entry


def blob(directory, data, media_type):
    hexdigest = hashlib.sha256(data).hexdigest()
    (directory / hexdigest).write_bytes(data)
    return {"mediaType": f"application/vnd.oci.{media_type}", "digest": f"sha256:{hexdigest}",
            "size": len(data)}


def build(work, busybox):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The offline image recipe requires Linux x86-64.")
    if sys.implementation.name != "cpython":
        raise RuntimeError("The offline image recipe requires relocatable CPython.")
    check_busybox(busybox)
    prefix = Path(sys.base_prefix)
    interpreter = Path(sys.executable).resolve()
    stdlib = Path(sysconfig.get_path("stdlib"))
    root = work.resolve() / "rootfs"
    (root / "bin").mkdir(parents=True)
    shutil.copyfile(busybox, root / "bin/busybox").chmod(0o755)
    for applet in ("sh", "dirname"):
        (root / "bin" / applet).symlink_to("busybox")
    (root / "usr/local/bin").mkdir(parents=True)
    staged_python = root / "usr/local/bin/python3"
    shutil.copyfile(interpreter, staged_python).chmod(0o755)
    add_libraries(root, prefix, interpreter, staged_python)
    staged_stdlib = root / "usr/local/lib" / stdlib.name
    shutil.copytree(stdlib, staged_stdlib,
                    ignore=shutil.ignore_patterns("__pycache__", "site-packages", "*.pyc",
                                                  "_tkinter.*", "test", "idlelib", "ensurepip"))
    for staged in sorted(staged_stdlib.glob("lib-dynload/*.so")):
        add_libraries(root, prefix, stdlib / staged.relative_to(staged_stdlib), staged)
    (root / "tmp").mkdir(mode=0o1777)
    (root / "tmp").chmod(0o1777)
    (root / "var/tmp").mkdir(parents=True)

    layout = work / "image-layout"
    blobs = layout / "blobs/sha256"
    blobs.mkdir(parents=True)
    layer = work / "layer.tar"
    with tarfile.open(layer, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(root.iterdir()):
            tar.add(path, arcname=path.name, filter=normalized)
    with layer.open("rb") as stream:
        layer_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    layer.replace(blobs / layer_hash)
    layer_digest = f"sha256:{layer_hash}"
    config = blob(blobs, json.dumps({
        "architecture": "amd64", "os": "linux",
        "config": {"Env": ["PATH=/usr/local/bin:/usr/bin:/bin"]},
        "rootfs": {"type": "layers", "diff_ids": [layer_digest]},
    }).encode(), "image.config.v1+json")
    manifest = blob(blobs, json.dumps({
        "schemaVersion": 2, "config": config,
        "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar",
                    "digest": layer_digest, "size": (blobs / layer_hash).stat().st_size}],
    }).encode(), "image.manifest.v1+json")
    (layout / "index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [manifest]}) + "\n")
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}\n')
    print(manifest["digest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="empty scratch directory")
    parser.add_argument("--busybox", type=Path, required=True, help="local static BusyBox binary")
    args = parser.parse_args()
    try:
        build(args.work, args.busybox)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"build_image.py: {error}\n")
