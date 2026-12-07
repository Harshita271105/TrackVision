"""
probe_memory.py - Windows process-memory measurement (Stage 3B-2, step 3).

Standard library only (ctypes, sys, dataclasses). Safe to import on any platform: no
Windows API is loaded at import time. Measurement itself is Windows-only and raises
UnsupportedPlatformError elsewhere (call is_supported() first to skip it).

All sizes are in BYTES (1 KiB = 1024 bytes). The three figures come from the Windows
PSAPI function GetProcessMemoryInfo, which fills a PROCESS_MEMORY_COUNTERS_EX
structure for the CURRENT process:

  working_set       <- WorkingSetSize
      Bytes of this process's pages that are currently resident in physical RAM,
      including pages shared with other processes (for example DLL code). It grows
      when memory is TOUCHED and can shrink when Windows trims the process under
      memory pressure.
  peak_working_set  <- PeakWorkingSetSize
      The highest working set since the process started. It never decreases and cannot
      be reset, so if a later reading is higher than an earlier one, the peak was
      raised in between; if it is equal, the peak in between was no higher.
  private_usage     <- PrivateUsage
      The process's private commit charge: bytes of memory committed to this process
      alone (heap, stacks, private allocations). Memory counts here as soon as it is
      committed, even if it has never been touched or has been paged out, so this can
      be larger or smaller than the working set.

In Task Manager's Details tab these should correspond to the "Working set (memory)",
"Peak working set (memory)" and "Commit size" columns. The default "Memory" column of
the Processes tab is a different measure (active private working set) and will differ.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Callable, Optional

_UNITS = ("B", "KiB", "MiB", "GiB", "TiB")


class MemoryMeasurementError(RuntimeError):
    """The Windows memory API could not be loaded or returned an error."""


class UnsupportedPlatformError(MemoryMeasurementError):
    """Memory measurement was requested on a platform other than Windows."""


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    """Layout of the Windows PROCESS_MEMORY_COUNTERS_EX structure (psapi.h).

    DWORD fields are 32-bit unsigned; SIZE_T fields are pointer-sized unsigned
    (c_size_t), so the structure is 80 bytes on 64-bit Windows and 44 on 32-bit.
    This class only describes memory layout and is safe to define on any platform.
    """

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class MemorySnapshot:
    """One reading of this process's memory, in bytes (see the module docstring)."""

    working_set: int
    peak_working_set: int
    private_usage: int


@dataclass(frozen=True)
class MemoryDelta:
    """after - before for each field, in bytes. Values can be negative: a working set
    can shrink, and private usage drops when memory is released."""

    working_set: int
    peak_working_set: int
    private_usage: int


# --------------------------------------------------------------------------- #
# Formatting and difference helpers (pure, any platform)
# --------------------------------------------------------------------------- #
def format_bytes(num_bytes: int, signed: bool = False) -> str:
    """Human-readable binary size: '0 B', '1023 B', '1.5 KiB', '100.0 MiB', '2.0 GiB'.

    Uses 1024-based units up to TiB (larger values stay in TiB, e.g. '5120.0 TiB').
    Bytes are shown as whole numbers; larger units with one decimal. A value that
    would round up to 1024.0 of one unit is shown in the next unit instead
    (1048575 -> '1.0 MiB'). Negative values keep their '-' sign; signed=True also
    puts '+' in front of positive values (zero has no sign). Only ints are accepted.
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
        raise TypeError(f"num_bytes must be an int, got {num_bytes!r}")

    value = float(num_bytes)
    unit = 0
    while unit < len(_UNITS) - 1 and round(abs(value), 1) >= 1024:
        value /= 1024
        unit += 1

    sign = "+" if signed and num_bytes > 0 else ""
    if unit == 0:
        return f"{sign}{num_bytes} B"
    return f"{sign}{value:.1f} {_UNITS[unit]}"


def format_snapshot(snapshot: MemorySnapshot) -> str:
    """One line: working set, peak working set and private usage."""
    return (
        f"working set {format_bytes(snapshot.working_set)} | "
        f"peak working set {format_bytes(snapshot.peak_working_set)} | "
        f"private usage {format_bytes(snapshot.private_usage)}"
    )


def format_delta(delta: MemoryDelta) -> str:
    """One line like format_snapshot, with explicit +/- signs."""
    return (
        f"working set {format_bytes(delta.working_set, signed=True)} | "
        f"peak working set {format_bytes(delta.peak_working_set, signed=True)} | "
        f"private usage {format_bytes(delta.private_usage, signed=True)}"
    )


def memory_difference(before: MemorySnapshot, after: MemorySnapshot) -> MemoryDelta:
    """after - before, field by field. The peak field is >= 0 for readings taken in
    order, because the peak working set never decreases."""
    return MemoryDelta(
        working_set=after.working_set - before.working_set,
        peak_working_set=after.peak_working_set - before.peak_working_set,
        private_usage=after.private_usage - before.private_usage,
    )


def snapshot_from_counters(counters: PROCESS_MEMORY_COUNTERS_EX) -> MemorySnapshot:
    """Pick the three fields we report out of a filled counters structure."""
    return MemorySnapshot(
        working_set=int(counters.WorkingSetSize),
        peak_working_set=int(counters.PeakWorkingSetSize),
        private_usage=int(counters.PrivateUsage),
    )


# --------------------------------------------------------------------------- #
# Windows measurement
# --------------------------------------------------------------------------- #
# Cached function that fills a counters structure for the current process.
_fill_counters: Optional[Callable[[PROCESS_MEMORY_COUNTERS_EX], int]] = None


def is_supported() -> bool:
    """True on Windows, where memory measurement is available."""
    return sys.platform == "win32"


def _last_error_code() -> int:
    """The Windows last-error code saved by ctypes, or 0 where that does not exist."""
    getter = getattr(ctypes, "get_last_error", None)
    return int(getter()) if getter is not None else 0


def _describe_windows_error(code: int) -> str:
    """Windows' text for an error code; 'unknown error' if it cannot be obtained."""
    formatter = getattr(ctypes, "FormatError", None)
    if formatter is None:
        return "unknown error"
    try:
        text = formatter(code).strip()
    except Exception:
        return "unknown error"
    return text or "unknown error"


def _load_api() -> Callable[[PROCESS_MEMORY_COUNTERS_EX], int]:
    """Load the Windows functions once and return fill(counters) -> nonzero on success.

    Windows only (uses ctypes.WinDLL). Declares argument and result types explicitly so
    64-bit handles and sizes are passed correctly.
    """
    global _fill_counters
    if _fill_counters is not None:
        return _fill_counters

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)

        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = ctypes.c_void_p  # pseudo-handle for this process

        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            ctypes.c_void_p,  # HANDLE hProcess
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),  # PPROCESS_MEMORY_COUNTERS
            ctypes.c_uint32,  # DWORD cb
        ]
        get_process_memory_info.restype = ctypes.c_int  # BOOL
    except (OSError, AttributeError) as exc:
        raise MemoryMeasurementError(
            f"could not load the Windows memory API (kernel32/psapi): {exc}"
        ) from exc

    def fill(counters: PROCESS_MEMORY_COUNTERS_EX) -> int:
        return get_process_memory_info(
            get_current_process(), ctypes.byref(counters), ctypes.sizeof(counters)
        )

    _fill_counters = fill
    return fill


def _query_process_counters() -> PROCESS_MEMORY_COUNTERS_EX:
    fill = _load_api()
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    if not fill(counters):
        code = _last_error_code()
        raise MemoryMeasurementError(
            f"GetProcessMemoryInfo failed with Windows error {code}: "
            f"{_describe_windows_error(code)}"
        )
    return counters


def read_process_memory() -> MemorySnapshot:
    """Measure the current process's memory (Windows only).

    Raises UnsupportedPlatformError on other platforms and MemoryMeasurementError if
    the Windows API cannot be loaded or reports a failure.
    """
    if not is_supported():
        raise UnsupportedPlatformError(
            f"process-memory measurement requires Windows (this platform is "
            f"{sys.platform!r}); call is_supported() first to skip it"
        )
    return snapshot_from_counters(_query_process_counters())