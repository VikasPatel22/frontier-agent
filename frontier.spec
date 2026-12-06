# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [("frontieragent/bundle", "frontieragent/bundle")]
binaries = []
hiddenimports = [
    "frontieragent",
    "frontieragent.cli",
    "frontieragent.lsp",
    "frontieragent.mcp",
    "frontieragent.tools.browser",
]

for pkg in ("frontierharness", "loopcircuit", "groundanchor", "searchharnes", "tuiharness"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ["frontieragent/__main__.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="frontier",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
)
