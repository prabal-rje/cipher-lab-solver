"""Modal side of the paper suite: function shapes, images, the app, billing and the launcher.

Only ``app``, ``images`` and ``backend`` import the Modal SDK. The launcher core, the
ledger and the dry run use the standard library and the suite, so a dry run never loads
the SDK.
"""

from __future__ import annotations

__all__: list[str] = []
