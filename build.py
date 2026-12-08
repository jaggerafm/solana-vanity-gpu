"""Build the Windows binaries:  python build.py [output folder, default "dist"]

  <out>/Solana.exe                    portable single-file app
  <out>/SolanaVanitySetup-<ver>.exe   installer (needs Inno Setup 6; skipped if it is not installed)

The CUDA kernel is precompiled to PTX and bundled, so the binaries only need an NVIDIA driver.
"""
import glob
import os
import shutil
import subprocess
import sys

import vanity_engine as engine

VERSION = "2.0.0"
OUT = sys.argv[1] if len(sys.argv) > 1 else "dist"

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)

for stale in glob.glob("vanity_kernel_*.ptx"):
    os.remove(stale)
ptx_name = engine.kernel_ptx_name()
with open(ptx_name, "wb") as fh:
    fh.write(engine.compile_ptx())
print("compiled", ptx_name)


def pyinstaller(*mode):
    subprocess.check_call([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--noconsole", *mode,
        "--name", "Solana", "--icon", "solicon.ico",
        "--add-data", "solicon.ico;.",
        "--add-data", "vanity_kernel.cu;.",
        "--add-data", f"{ptx_name};.",
        "--collect-data", "customtkinter",
        "--exclude-module", "torch", "--exclude-module", "matplotlib",
        "solana_vanity_gui.py",
    ])


pyinstaller("--onefile", "--distpath", OUT)
print("built", os.path.join(OUT, "Solana.exe"))

# The installer ships an unpacked build: it starts faster than the single-file exe.
pyinstaller("--onedir", "--distpath", os.path.join(OUT, "app"))
candidates = [shutil.which("iscc")] + [
    os.path.join(os.environ.get(var, ""), sub, "Inno Setup 6", "ISCC.exe")
    for var, sub in (("LOCALAPPDATA", "Programs"), ("ProgramFiles(x86)", ""), ("ProgramFiles", ""))
]
iscc = next((c for c in candidates if c and os.path.isfile(c)), None)
if iscc:
    subprocess.check_call([iscc, f"/DAppVersion={VERSION}", f"/DOut={OUT}", "/Q", "installer.iss"])
    print("built", os.path.join(OUT, f"SolanaVanitySetup-{VERSION}.exe"))
else:
    print("Inno Setup 6 not found - skipped the installer (winget install JRSoftware.InnoSetup)")
