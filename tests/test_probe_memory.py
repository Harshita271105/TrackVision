"""Unit tests for experiments/rtdetr_probe/probe_memory.py (standard library only).

Most tests run on any platform, using patched platform checks and fake Windows APIs.
Tests that call the real Windows API are skipped on other platforms.
"""

import ctypes
import dataclasses
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROBE_DIR = Path(__file__).resolve().parents[1] / "experiments" / "rtdetr_probe"
sys.path.insert(0, str(PROBE_DIR))

import probe_memory  # noqa: E402
from probe_memory import (  # noqa: E402
    PROCESS_MEMORY_COUNTERS_EX,
    MemoryDelta,
    MemoryMeasurementError,
    MemorySnapshot,
    UnsupportedPlatformError,
    format_bytes,
    format_delta,
    format_snapshot,
    memory_difference,
    snapshot_from_counters,
)

MIB = 1024 * 1024


class TestFormatBytes(unittest.TestCase):
    def test_small_values_are_shown_in_whole_bytes(self):
        self.assertEqual(
            [format_bytes(n) for n in (0, 1, 1023)], ["0 B", "1 B", "1023 B"]
        )

    def test_binary_units(self):
        cases = {
            1024: "1.0 KiB",
            1536: "1.5 KiB",
            MIB: "1.0 MiB",
            100 * MIB: "100.0 MiB",
            1024**3: "1.0 GiB",
            1024**4: "1.0 TiB",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(format_bytes(value), expected)

    def test_values_just_below_a_unit_boundary_roll_over(self):
        self.assertEqual(format_bytes(MIB - 1), "1.0 MiB")
        self.assertEqual(format_bytes(1024**3 - 1), "1.0 GiB")

    def test_negative_values_keep_their_sign(self):
        self.assertEqual(format_bytes(-1536), "-1.5 KiB")
        self.assertEqual(format_bytes(-5), "-5 B")
        self.assertEqual(format_bytes(-(MIB - 1)), "-1.0 MiB")

    def test_signed_option_adds_plus_for_positive_values_only(self):
        self.assertEqual(format_bytes(1536, signed=True), "+1.5 KiB")
        self.assertEqual(format_bytes(-1536, signed=True), "-1.5 KiB")
        self.assertEqual(format_bytes(5, signed=True), "+5 B")
        self.assertEqual(format_bytes(0, signed=True), "0 B")

    def test_very_large_values_stay_in_the_largest_unit(self):
        self.assertEqual(format_bytes(5 * 1024**5), "5120.0 TiB")

    def test_non_integers_raise(self):
        for bad in (1.5, "1", None, True):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    format_bytes(bad)


class TestSnapshotAndDelta(unittest.TestCase):
    def test_snapshot_from_counters_maps_the_right_fields(self):
        counters = PROCESS_MEMORY_COUNTERS_EX()
        # Distinct values everywhere so that a mixed-up field would be caught.
        counters.PeakWorkingSetSize = 150
        counters.WorkingSetSize = 100
        counters.PagefileUsage = 999
        counters.PeakPagefileUsage = 888
        counters.QuotaPagedPoolUsage = 777
        counters.PrivateUsage = 80
        self.assertEqual(snapshot_from_counters(counters), MemorySnapshot(100, 150, 80))

    def test_memory_difference_is_after_minus_before(self):
        before = MemorySnapshot(working_set=100, peak_working_set=150, private_usage=80)
        after = MemorySnapshot(working_set=130, peak_working_set=150, private_usage=60)
        self.assertEqual(memory_difference(before, after), MemoryDelta(30, 0, -20))

    def test_difference_of_identical_snapshots_is_zero(self):
        snap = MemorySnapshot(1, 2, 3)
        self.assertEqual(memory_difference(snap, snap), MemoryDelta(0, 0, 0))

    def test_snapshot_is_immutable(self):
        snap = MemorySnapshot(1, 2, 3)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            snap.working_set = 5

    def test_formatted_text_contains_each_value_and_label(self):
        snap = MemorySnapshot(100 * MIB, 120 * MIB, 90 * MIB)
        text = format_snapshot(snap)
        for expected in ("working set 100.0 MiB", "peak working set 120.0 MiB", "private usage 90.0 MiB"):
            self.assertIn(expected, text)
        delta_text = format_delta(MemoryDelta(30 * MIB, 0, -20 * MIB))
        for expected in ("working set +30.0 MiB", "peak working set 0 B", "private usage -20.0 MiB"):
            self.assertIn(expected, delta_text)


class TestStructureLayout(unittest.TestCase):
    def test_structure_matches_the_windows_layout(self):
        names = [name for name, _ in PROCESS_MEMORY_COUNTERS_EX._fields_]
        self.assertEqual(
            names,
            [
                "cb",
                "PageFaultCount",
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
                "PrivateUsage",
            ],
        )
        size_t = ctypes.sizeof(ctypes.c_size_t)
        # Two 32-bit DWORDs followed by nine pointer-sized SIZE_T fields: 80 bytes on
        # 64-bit Windows, 44 bytes on 32-bit Windows.
        self.assertEqual(ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX), 8 + 9 * size_t)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.cb.offset, 0)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.PageFaultCount.offset, 4)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.PeakWorkingSetSize.offset, 8)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.WorkingSetSize.offset, 8 + size_t)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.PrivateUsage.offset, 8 + 8 * size_t)

    def test_field_widths(self):
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.cb.size, 4)
        self.assertEqual(PROCESS_MEMORY_COUNTERS_EX.PageFaultCount.size, 4)
        for name in ("PeakWorkingSetSize", "WorkingSetSize", "PrivateUsage"):
            with self.subTest(field=name):
                self.assertEqual(
                    getattr(PROCESS_MEMORY_COUNTERS_EX, name).size, ctypes.sizeof(ctypes.c_size_t)
                )


class TestPlatformGuard(unittest.TestCase):
    def test_is_supported_follows_sys_platform(self):
        for platform, expected in (("win32", True), ("linux", False), ("darwin", False)):
            with self.subTest(platform=platform):
                with mock.patch.object(sys, "platform", platform):
                    self.assertIs(probe_memory.is_supported(), expected)

    def test_non_windows_measurement_raises_a_clear_error(self):
        with mock.patch.object(sys, "platform", "linux"):
            with self.assertRaises(UnsupportedPlatformError) as caught:
                probe_memory.read_process_memory()
        message = str(caught.exception)
        self.assertIn("Windows", message)
        self.assertIn("linux", message)
        self.assertIsInstance(caught.exception, MemoryMeasurementError)
        self.assertIsInstance(caught.exception, RuntimeError)

    def test_importing_does_not_pull_in_heavy_libraries(self):
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(PROBE_DIR)!r}); "
            "import probe_memory; "
            "print('torch' in sys.modules, 'transformers' in sys.modules, 'PIL' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "False False False")


class TestApiHandling(unittest.TestCase):
    """The Windows API is replaced by fakes, so these run on every platform."""

    def test_api_failure_raises_with_the_windows_error_code(self):
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(probe_memory, "_load_api", return_value=lambda counters: 0), \
                mock.patch.object(probe_memory, "_last_error_code", return_value=5), \
                mock.patch.object(probe_memory, "_describe_windows_error", return_value="Access is denied."):
            with self.assertRaises(MemoryMeasurementError) as caught:
                probe_memory.read_process_memory()
        message = str(caught.exception)
        for expected in ("GetProcessMemoryInfo", "5", "Access is denied."):
            self.assertIn(expected, message)

    def test_successful_fake_api_is_converted_to_a_snapshot(self):
        calls = []

        def fake_fill(counters):
            # The structure size must be declared before the call, as Windows requires.
            self.assertEqual(counters.cb, ctypes.sizeof(counters))
            counters.WorkingSetSize = 100
            counters.PeakWorkingSetSize = 150
            counters.PrivateUsage = 80
            calls.append(1)
            return 1

        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(probe_memory, "_load_api", return_value=fake_fill):
            snapshot = probe_memory.read_process_memory()
        self.assertEqual(snapshot, MemorySnapshot(100, 150, 80))
        self.assertEqual(len(calls), 1)

    def test_api_loading_failures_are_reported_clearly(self):
        # DLL cannot be opened.
        with mock.patch.object(probe_memory, "_fill_counters", None), \
                mock.patch.object(ctypes, "WinDLL", side_effect=OSError("no such dll"), create=True):
            with self.assertRaisesRegex(MemoryMeasurementError, "could not load"):
                probe_memory._load_api()
        # DLL opens but lacks the expected function.
        with mock.patch.object(probe_memory, "_fill_counters", None), \
                mock.patch.object(ctypes, "WinDLL", return_value=types.SimpleNamespace(), create=True):
            with self.assertRaisesRegex(MemoryMeasurementError, "could not load"):
                probe_memory._load_api()

    def test_error_helpers_never_raise(self):
        self.assertIsInstance(probe_memory._last_error_code(), int)
        description = probe_memory._describe_windows_error(0)
        self.assertIsInstance(description, str)
        self.assertTrue(description)

    def test_loader_declares_prototypes_and_passes_the_current_process_handle(self):
        class FakeFunction:
            def __init__(self, result):
                self.result = result
                self.argtypes = None
                self.restype = None
                self.calls = []

            def __call__(self, *args):
                self.calls.append(args)
                return self.result

        get_current_process = FakeFunction(42)
        get_process_memory_info = FakeFunction(1)
        libraries = {
            "kernel32": types.SimpleNamespace(GetCurrentProcess=get_current_process),
            "psapi": types.SimpleNamespace(GetProcessMemoryInfo=get_process_memory_info),
        }
        opened = []

        def fake_windll(name, use_last_error=False):
            opened.append((name, use_last_error))
            return libraries[name]

        with mock.patch.object(probe_memory, "_fill_counters", None), \
                mock.patch.object(ctypes, "WinDLL", fake_windll, create=True):
            fill = probe_memory._load_api()
            counters = PROCESS_MEMORY_COUNTERS_EX()
            result = fill(counters)

        self.assertEqual(result, 1)
        self.assertEqual(sorted(opened), [("kernel32", True), ("psapi", True)])
        self.assertEqual(get_current_process.argtypes, [])
        self.assertIs(get_current_process.restype, ctypes.c_void_p)
        self.assertEqual(
            get_process_memory_info.argtypes,
            [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), ctypes.c_uint32],
        )
        self.assertIs(get_process_memory_info.restype, ctypes.c_int)
        handle, reference, size = get_process_memory_info.calls[0]
        self.assertEqual(handle, 42)
        self.assertEqual(size, ctypes.sizeof(counters))
        self.assertEqual(type(reference).__name__, "CArgObject")  # what ctypes.byref returns


@unittest.skipUnless(sys.platform == "win32", "calls the real Windows memory API")
class TestRealWindowsMeasurement(unittest.TestCase):
    SIZE = 100 * MIB
    PAGE = 4096
    SLACK = 0.7  # allow for background activity and for Windows trimming the working set

    def test_real_reading_is_plausible(self):
        snap = probe_memory.read_process_memory()
        self.assertGreater(snap.working_set, MIB)       # a Python process is bigger than 1 MiB
        self.assertGreater(snap.private_usage, 0)
        self.assertGreaterEqual(snap.peak_working_set, snap.working_set)

    def test_peak_working_set_never_decreases(self):
        first = probe_memory.read_process_memory()
        second = probe_memory.read_process_memory()
        self.assertGreaterEqual(second.peak_working_set, first.peak_working_set)

    def test_touching_allocated_pages_raises_working_set_and_private_usage(self):
        before = probe_memory.read_process_memory()
        buf = bytearray(self.SIZE)
        # Whether bytearray() writes to its pages depends on the Python build, so write
        # one byte into every 4 KiB page ourselves: this guarantees the pages are touched.
        buf[:: self.PAGE] = b"\x01" * len(range(0, self.SIZE, self.PAGE))
        try:
            after = probe_memory.read_process_memory()
            self.assertEqual(buf[0], 1)  # keep the buffer alive until after the reading
        finally:
            del buf
        delta = memory_difference(before, after)
        minimum = int(self.SLACK * self.SIZE)
        self.assertGreaterEqual(
            delta.working_set, minimum, f"working set grew by only {format_bytes(delta.working_set)}"
        )
        self.assertGreaterEqual(
            delta.private_usage, minimum, f"private usage grew by only {format_bytes(delta.private_usage)}"
        )
        self.assertGreaterEqual(after.peak_working_set, after.working_set)

    def test_committed_but_untouched_memory_counts_as_private_usage_not_working_set(self):
        MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        kernel32.VirtualAlloc.restype = ctypes.c_void_p
        kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        kernel32.VirtualFree.restype = ctypes.c_int

        before = probe_memory.read_process_memory()
        address = kernel32.VirtualAlloc(None, self.SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        self.assertTrue(address, "VirtualAlloc failed")
        try:
            committed = probe_memory.read_process_memory()  # committed, not yet touched
            ctypes.memset(address, 1, self.SIZE)            # now touch every page
            touched = probe_memory.read_process_memory()
        finally:
            kernel32.VirtualFree(address, 0, MEM_RELEASE)

        after_commit = memory_difference(before, committed)
        after_touch = memory_difference(committed, touched)
        self.assertGreaterEqual(after_commit.private_usage, int(0.9 * self.SIZE))
        self.assertLess(after_commit.working_set, self.SIZE // 2)
        self.assertGreaterEqual(after_touch.working_set, int(self.SLACK * self.SIZE))


if __name__ == "__main__":
    unittest.main()