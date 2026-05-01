# -*- mode: python ; coding: utf-8 -*-

import os
import site
from importlib import metadata

from packaging.requirements import Requirement

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata


block_cipher = None

datas = [
    ("model", "model"),
]
binaries = []
hiddenimports = []


def paddlex_extra_distributions(*extra_names):
    dist_names = set()
    for dep_spec in metadata.requires("paddlex") or []:
        for extra_name in extra_names:
            marker = f'extra == "{extra_name}"'
            alt_marker = f"extra == '{extra_name}'"
            if marker not in dep_spec and alt_marker not in dep_spec:
                continue
            req = Requirement(dep_spec.split(";", 1)[0].strip())
            dist_names.add(req.name)
    return sorted(dist_names)


def append_nvidia_files_from_dist(dist_name):
    try:
        dist = metadata.distribution(dist_name)
    except Exception:
        return

    for file_entry in dist.files or []:
        rel_path = str(file_entry).replace("\\", "/")
        if not rel_path.startswith("nvidia/"):
            continue

        src = str(dist.locate_file(file_entry))
        if not os.path.isfile(src):
            continue

        dest = os.path.dirname(rel_path)
        if src.lower().endswith((".dll", ".pyd")):
            binaries.append((src, dest))
        else:
            datas.append((src, dest))


def dedupe_tuples(items):
    seen = set()
    result = []
    for src, dest in items:
        key = (os.path.normcase(os.path.normpath(src)), dest.replace("\\", "/"))
        if key in seen:
            continue
        seen.add(key)
        result.append((src, dest))
    return result

for package in (
    "paddle",
    "paddleocr",
    "paddlex",
    "cv2",
    "PIL",
    "numpy",
    "flask",
    "werkzeug",
    "yaml",
    "pypdfium2",
    "pypdfium2_raw",
):
    try:
        package_datas, package_binaries, package_hiddenimports = collect_all(package)
        datas += package_datas
        binaries += package_binaries
        hiddenimports += package_hiddenimports
    except Exception:
        hiddenimports += collect_submodules(package)

metadata_dists = [
    "paddlepaddle-gpu",
    "paddleocr",
    "paddlex",
]

metadata_dists += paddlex_extra_distributions("ocr-core", "ocr")

cu12_dists = [
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cufft-cu12",
    "nvidia-curand-cu12",
    "nvidia-cusolver-cu12",
    "nvidia-cusparse-cu12",
    "nvidia-nvjitlink-cu12",
]

metadata_dists += cu12_dists

for dist in metadata.distributions():
    name = dist.metadata.get("Name", "")
    if name.startswith("nvidia-") and name not in metadata_dists:
        metadata_dists.append(name)

for dist_name in metadata_dists:
    try:
        datas += copy_metadata(dist_name)
    except Exception:
        pass

for dist_name in cu12_dists:
    append_nvidia_files_from_dist(dist_name)

binaries = dedupe_tuples(binaries)
datas = dedupe_tuples(datas)


a = Analysis(
    ["new_ocrServer.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="old-ocr-gpu",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="old-ocr-gpu",
)
