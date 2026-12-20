"""Embedded analytical SQL over Parquet, CSV, JSON and Arrow."""

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any, Literal, Protocol, final

import pandas
import polars
import pyarrow

__version__: str

class _ArrowStream(Protocol):
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

class _ArrowArray(Protocol):
    def __arrow_c_array__(
        self, requested_schema: object | None = None
    ) -> tuple[object, object]: ...

class Error(Exception):
    """A statement failed."""

class UserError(Error):
    """The statement, the data or the settings are at fault."""

class ResourceError(Error):
    """Out of memory, disk or time. A larger limit may help."""

class InternalError(Error):
    """A bug in Cuberel."""

    report: str
    """What a bug report needs. May contain values from the data."""

_Parameters = Sequence[Any] | Mapping[str, Any]

def connect(
    path: str | PathLike[str] | None = None,
    *,
    read_only: bool = False,
    memory_limit: int | str | None = None,
    threads: int | None = None,
    device: Literal["auto", "cpu", "metal"] = "auto",
    timeout: float | None = None,
    spill_directory: str | PathLike[str] | None = None,
) -> Connection:
    """Open the database in the directory ``path``, or make one there.

    Without a path its tables are in memory.

    Every setting has a default that suits the machine: all processors, 60% of
    the memory, and the Metal device of a Mac.
    """

def sql(query: str, parameters: _Parameters | None = None) -> Result:
    """Run a statement on a database that this module opens once."""

@final
class Connection:
    """An open database. Threads may share it."""

    @property
    def device(self) -> tuple[str, str]:
        """Which device queries use, and why."""

    def sql(self, query: str, parameters: _Parameters | None = None) -> Result:
        """Run one SQL statement.

        A query's rows are computed as they are read; any other statement has
        taken effect when this returns. ``parameters`` is a list for ``$1``,
        ``$2`` or a dict for ``$name``.
        """

    def register(self, name: str, data: _ArrowStream | _ArrowArray) -> None:
        """Make ``data`` a table of this connection, in place of one of that name.

        ``CREATE TABLE ... AS SELECT * FROM name`` keeps it.
        """

    def interrupt(self) -> None:
        """Stop every query of this connection, from another thread."""

@final
class Result:
    """The rows of a statement, which can be read once."""

    @property
    def columns(self) -> list[str]: ...
    def arrow(self) -> pyarrow.Table: ...
    def df(self) -> pandas.DataFrame: ...
    def pl(self) -> polars.DataFrame: ...
    def fetchall(self) -> list[tuple[Any, ...]]: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...
