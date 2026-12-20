"""Adds (or removes) Pitchside shortcuts on your Desktop and in the Start menu.
Windows only. install-windows.bat runs this for you.

    python -m pitchside.shortcuts            add the shortcuts
    python -m pitchside.shortcuts --remove   remove them
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .config import APP_DIR

ICON = Path(__file__).resolve().parent / "assets" / "icon.ico"

# Values are passed in environment variables so paths with spaces or quotes
# can't break the script.
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$places = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))
foreach ($dir in $places) {
    $path = Join-Path $dir 'Pitchside.lnk'
    if ($env:PITCHSIDE_REMOVE -eq '1') {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path; Write-Output "removed $path" }
        continue
    }
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $env:PITCHSIDE_TARGET
    $s.Arguments = $env:PITCHSIDE_ARGS
    $s.WorkingDirectory = $env:PITCHSIDE_WORKDIR
    $s.IconLocation = $env:PITCHSIDE_ICON + ',0'
    $s.Description = 'Pitchside - your FIFA 19 voice buddy'
    $s.Save()
    Write-Output "added $path"
}
"""


def shortcut_env(python_exe: Path, remove: bool = False) -> dict:
    """Environment for SCRIPT: the shortcut opens the window with pythonw
    (no black console window) from the pitchside folder."""
    pythonw = python_exe.with_name("pythonw.exe")
    return {
        "PITCHSIDE_TARGET": str(pythonw if pythonw.exists() else python_exe),
        "PITCHSIDE_ARGS": "-m pitchside.gui",
        "PITCHSIDE_WORKDIR": str(APP_DIR),
        "PITCHSIDE_ICON": str(ICON),
        "PITCHSIDE_REMOVE": "1" if remove else "0",
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    remove = "--remove" in argv
    if sys.platform != "win32":
        print("Shortcuts are only made on Windows. Run the app with: python -m pitchside app")
        return 0
    env = dict(os.environ)
    env.update(shortcut_env(Path(sys.executable), remove))
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", SCRIPT],
        env=env,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print("Couldn't create the shortcuts:\n" + result.stderr.strip(), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
