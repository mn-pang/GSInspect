"""Cross-platform filename helpers.

Windows and Linux compatibility requires that no generated filename component
contains any of the reserved characters ``< > : " / \\ | ? *``.  Identifiers
(view IDs, target IDs, labels) are kept unchanged in JSON records, but are
sanitized when used as filesystem path components.
"""

from __future__ import annotations

FORBIDDEN_FILENAME_CHARS = '<>:"/\\|?*'


def safe_filename_component(value: object) -> str:
    """Return a single path component without Windows-reserved characters."""
    text = str(value)
    for char in FORBIDDEN_FILENAME_CHARS:
        text = text.replace(char, "_")
    # Control characters (including NUL) are also invalid on Windows.
    text = "".join("_" if ord(char) < 32 else char for char in text)
    return text or "_"


def posix_relative(path, root) -> str:
    """Return a POSIX-style relative path for serialized records.

    Accepts pathlib Path/PurePath objects (including PureWindowsPath in
    cross-platform tests) so JSON records never contain backslashes.
    """
    try:
        return path.relative_to(root).as_posix()
    except Exception:
        try:
            from pathlib import Path as _Path
            return _Path(path).relative_to(_Path(root)).as_posix()
        except Exception:
            return str(path).replace("\\", "/")


def normalize_posix_text(value) -> str:
    """Normalize a stored relative path string to forward slashes."""
    return str(value).replace("\\", "/")
