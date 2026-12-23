"""Names and shapes of the six Modal functions (standard library only).

The app declares its functions from this table, and the prices in ``cost`` come from
the same shapes. The baseline containers import this module, so it uses the standard
library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple

__all__ = [
    "APP_NAME",
    "FUNCTIONS",
    "SCALEDOWN_S",
    "VOLUME_NAME",
    "VOLUME_PATH",
    "FunctionShape",
]

APP_NAME: Final = "cipher-lab-paper"
VOLUME_NAME: Final = "cipher-lab-paper-starts"
VOLUME_PATH: Final = "/starts"
# An idle container stays up this long; the ledger adds it to every call.
SCALEDOWN_S: Final = 5


class FunctionShape(NamedTuple):
    """Resources, limits and image of one Modal function.

    ``image`` names the container image: ``solver`` (PyTorch), ``ctts`` or ``ct2``.
    ``volume`` mounts the start Volume at ``VOLUME_PATH``.
    """

    gpu: str | None
    cores: int
    memory_gib: int
    timeout_s: int
    startup_s: int
    max_containers: int
    image: str
    volume: bool


FUNCTIONS: Final[Mapping[str, FunctionShape]] = MappingProxyType(
    {
        "em_std": FunctionShape("H100!", 2, 24, 7_200, 300, 10, "solver", True),
        "em_long": FunctionShape("H100!", 2, 24, 14_400, 300, 10, "solver", True),
        "ctts": FunctionShape(None, 4, 4, 900, 300, 40, "ctts", False),
        "ct2_std": FunctionShape(None, 4, 4, 7_200, 300, 40, "ct2", False),
        "ct2_long": FunctionShape(None, 4, 4, 10_800, 300, 40, "ct2", False),
        "decode": FunctionShape(None, 4, 16, 3_600, 300, 40, "solver", True),
    }
)
