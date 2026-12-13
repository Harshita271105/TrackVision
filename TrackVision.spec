# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir build spec for TrackVision (offline Windows bundle)."""

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    collect_dynamic_libs,
)

ROOT = Path(SPECPATH)

# Application model weights are bundled under _internal/models.
datas = [
    (str(ROOT / "models"), "models"),
]

# EasyOCR ships model/configuration resources as package data.
datas += collect_data_files("easyocr")

# Hugging Face `kernels` reads python_depends.json at runtime using
# Path(__file__).parent. This JSON must be copied as real package data.
datas += collect_data_files("kernels")

# Include TorchVision native extensions required by RT-DETR.
torchvision_binaries = collect_dynamic_libs(
    "torchvision",
    search_patterns=["*.pyd"],
)

hiddenimports = (
    collect_submodules("transformers.models.rt_detr")
    + collect_submodules("transformers.models.dinov2")
    + collect_submodules("kernels")
    + ["faiss", "scipy.optimize", "skimage", "cv2", "PIL"]
)

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "src" / "main.py")],
    pathex=[str(ROOT)],
    binaries=torchvision_binaries, 
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TrackVision",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="TrackVision",
)
