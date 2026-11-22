"""Entry point: ``python -m fuzzy_app`` / ``fuzzy-app``."""

from __future__ import annotations

import os
import sys

# Variables a snap-packaged parent (e.g. the VSCode snap terminal) injects into child
# processes. They point GTK/GIO at the snap's own libraries and compiled GSettings schemas;
# Qt's GTK platform theme then reads a mismatched schema and GLib aborts the process.
_SNAP_LEAKED_VARS = (
    "GSETTINGS_SCHEMA_DIR",
    "GTK_PATH",
    "GTK_EXE_PREFIX",
    "GTK_IM_MODULE_FILE",
    "GIO_MODULE_DIR",
    "GDK_PIXBUF_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR",
    "LOCPATH",
)


def _sanitize_snap_environment(env: dict[str, str] = os.environ) -> None:  # type: ignore[assignment]
    """Undo environment leaked from a snap parent process, when we are not a snap ourselves."""
    snap = env.get("SNAP")
    if not snap or sys.executable.startswith(snap):
        return
    for name in _SNAP_LEAKED_VARS:
        env.pop(name, None)
    for name in [k for k in env if k.endswith("_VSCODE_SNAP_ORIG")]:
        original = env.pop(name)
        target = name.removesuffix("_VSCODE_SNAP_ORIG")
        if original:
            env[target] = original
        else:
            env.pop(target, None)


def main() -> int:
    """Start the GUI application."""
    _sanitize_snap_environment()

    from PySide6.QtWidgets import QApplication

    from fuzzy_app.gui.main_window import MainWindow
    from fuzzy_app.service import FuzzyWorkspaceService

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow(FuzzyWorkspaceService())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
