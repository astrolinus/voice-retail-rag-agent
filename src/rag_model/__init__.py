from __future__ import annotations

from pathlib import Path
import runpy
import sys


def main() -> int:
    """Launch the Streamlit Retail Store AI Assistant."""
    project_root = Path(__file__).resolve().parents[2]
    launcher_path = project_root / "launcher" / "launcher.py"
    if not launcher_path.is_file():
        raise FileNotFoundError(f"Launcher script not found at '{launcher_path}'.")

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    module_globals = runpy.run_path(str(launcher_path))
    return int(module_globals["main"]())
