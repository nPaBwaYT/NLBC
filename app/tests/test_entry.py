from fuzzy_app.__main__ import _sanitize_snap_environment


def test_snap_parent_environment_is_restored() -> None:
    env = {
        "SNAP": "/snap/code/274",
        "GSETTINGS_SCHEMA_DIR": "/home/u/snap/code/274/.local/share/glib-2.0/schemas",
        "GTK_PATH": "/snap/code/274/usr/lib/gtk-3.0",
        "XDG_DATA_DIRS": "/snap/code/274/usr/share:/usr/share",
        "XDG_DATA_DIRS_VSCODE_SNAP_ORIG": "/usr/share",
        "GDK_BACKEND_VSCODE_SNAP_ORIG": "",
        "GDK_BACKEND": "x11",
        "HOME": "/home/u",
    }
    _sanitize_snap_environment(env)
    assert env == {"SNAP": "/snap/code/274", "XDG_DATA_DIRS": "/usr/share", "HOME": "/home/u"}


def test_environment_without_snap_is_untouched() -> None:
    env = {"GTK_PATH": "/usr/lib/gtk-3.0", "HOME": "/home/u"}
    _sanitize_snap_environment(env)
    assert env == {"GTK_PATH": "/usr/lib/gtk-3.0", "HOME": "/home/u"}
