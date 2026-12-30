"""
System — ``pie:inferlet/system``.

The files a driver ships in the folder beside its module (``mine.wasm``,
``mine.share/``).
"""

from __future__ import annotations

import wit_world.imports.system as _system
from componentize_py_types import Err as _WitErr


async def shared(name: str) -> bytes | None:
    """The file ``name`` this program ships beside its module, read when
    asked; ``None`` where it ships none of that name. ``name`` is one file's
    name, not a path. Raises ``OSError`` for a file that is there and is not
    read (a link out of the folder, more than 64 MiB, a failed read)."""
    try:
        blob = await _system.shared(name)
    except _WitErr as e:
        raise OSError(e.value) from None
    return None if blob is None else blob.bytes()
