"""The disks connected to the PC, to choose where data is written.

:func:`list_disks` returns every drive Windows has a letter for, with its name, free
space and whether it is external. Windows reports most USB hard disks as *fixed*
drives, so "external" comes from the bus the disk is on (USB, FireWire, SD card) as
reported by ``IOCTL_STORAGE_QUERY_PROPERTY``, or from the drive being removable.

The volume serial number identifies a disk when Windows gives it a different letter
the next time it is plugged in (:func:`find_disk`, :func:`move_to_disk`).
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

log = logging.getLogger(__name__)

#: ``GetDriveTypeW`` results.
DRIVE_KINDS = {2: "removable", 3: "fixed", 4: "network", 5: "optical", 6: "RAM disk"}
#: ``STORAGE_BUS_TYPE`` values (winioctl.h).
BUS_NAMES = {1: "SCSI", 2: "ATAPI", 3: "ATA", 4: "FireWire", 5: "SSA", 6: "Fibre", 7: "USB",
             8: "RAID", 9: "iSCSI", 10: "SAS", 11: "SATA", 12: "SD", 13: "MMC", 14: "Virtual",
             15: "File-backed", 16: "Storage spaces", 17: "NVMe"}
EXTERNAL_BUSES = {"USB", "FireWire", "SD", "MMC"}


@dataclass(frozen=True)
class Disk:
    root: str  # "E:\\"
    label: str = ""
    kind: str = "fixed"  # see DRIVE_KINDS
    bus: str = ""
    product: str = ""
    serial: str = ""  # volume serial number, hex
    total_bytes: int = 0
    free_bytes: int = 0
    system: bool = False

    @property
    def external(self) -> bool:
        return self.kind == "removable" or self.bus in EXTERNAL_BUSES

    @property
    def letter(self) -> str:
        return self.root[:2]

    def describe(self) -> str:
        """``E:  My Passport  ·  external USB  ·  1.62 TB free of 2.00 TB``."""
        name = self.label or self.product or "Local disk"
        where = ("external " + (self.bus or "")).strip() if self.external else (
            "network" if self.kind == "network" else
            "system disk" if self.system else "internal")
        size = (f"{format_bytes(self.free_bytes)} free of {format_bytes(self.total_bytes)}"
                if self.total_bytes else "not ready")
        return f"{self.letter}  {name}  ·  {where}  ·  {size}"


def format_bytes(n: float) -> str:
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if n >= scale:
            return f"{n / scale:.3g} {unit}"
    return f"{n / 1e3:.3g} kB"


# --------------------------------------------------------------------------- Windows
def _windows_disks() -> list[Disk]:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetLogicalDrives.restype = wintypes.DWORD
    k32.GetDriveTypeW.argtypes = [wintypes.LPCWSTR]
    k32.SetErrorMode.argtypes = [wintypes.UINT]
    # Don't let Windows pop "insert a disk" dialogs for empty card readers.
    old_mode = k32.SetErrorMode(0x0001 | 0x8000)
    system_root = os.environ.get("SystemDrive", "C:").upper() + "\\"
    disks = []
    try:
        mask = k32.GetLogicalDrives()
        for i in range(26):
            if not mask & (1 << i):
                continue
            root = f"{chr(65 + i)}:\\"
            kind = DRIVE_KINDS.get(k32.GetDriveTypeW(root))
            if kind is None or kind == "optical":
                continue
            label, serial = _volume_info(k32, root)
            bus, product = _bus_and_product(k32, root[:2]) if kind != "network" else ("", "")
            try:
                usage = shutil.disk_usage(root)
                total, free = usage.total, usage.free
            except OSError:
                total = free = 0
            disks.append(Disk(root, label, kind, bus, product, serial, total, free,
                              root.upper() == system_root))
    finally:
        k32.SetErrorMode(old_mode)
    return disks


def _volume_info(k32, root: str) -> tuple[str, str]:
    import ctypes
    from ctypes import wintypes
    name = ctypes.create_unicode_buffer(261)
    serial = wintypes.DWORD()
    ok = k32.GetVolumeInformationW(ctypes.c_wchar_p(root), name, 261, ctypes.byref(serial),
                                   None, None, None, 0)
    return (name.value, f"{serial.value:08X}") if ok else ("", "")


def _bus_and_product(k32, letter: str) -> tuple[str, str]:
    """Bus type and model of the disk behind drive ``letter`` ("E:")."""
    import ctypes
    from ctypes import wintypes

    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                wintypes.HANDLE]
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID,
                                    wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    invalid = wintypes.HANDLE(-1).value
    # No access rights are needed to ask for the device descriptor (no admin).
    handle = k32.CreateFileW(f"\\\\.\\{letter}", 0, 3, None, 3, 0, None)
    if not handle or handle == invalid:
        return "", ""
    try:
        query = (ctypes.c_uint32 * 3)(0, 0, 0)  # StorageDeviceProperty, PropertyStandardQuery
        out = ctypes.create_string_buffer(1024)
        got = wintypes.DWORD()
        ioctl_storage_query_property = 0x002D1400
        if not k32.DeviceIoControl(handle, ioctl_storage_query_property, query,
                                   ctypes.sizeof(query), out, len(out), ctypes.byref(got), None):
            return "", ""
        raw = out.raw[:got.value]
        # STORAGE_DEVICE_DESCRIPTOR: Version, Size (DWORD), 4 bytes, then the offsets
        # VendorId, ProductId, ProductRevision, SerialNumber (DWORD) and BusType (DWORD).
        def dword(at: int) -> int:
            return int.from_bytes(raw[at:at + 4], "little") if len(raw) >= at + 4 else 0

        def text(offset: int) -> str:
            if not offset or offset >= len(raw):
                return ""
            return raw[offset:raw.index(b"\0", offset)].decode("ascii", "replace").strip()
        vendor, product = text(dword(12)), text(dword(16))
        bus = BUS_NAMES.get(dword(28), "")
        return bus, " ".join(p for p in (vendor, product) if p)
    except Exception as exc:  # unusual drivers: the letter is still listed
        log.debug("No storage descriptor for %s: %s", letter, exc)
        return "", ""
    finally:
        k32.CloseHandle(handle)


# --------------------------------------------------------------------------- API
def list_disks() -> list[Disk]:
    """The drives data can be written to: external ones first, then by letter."""
    if sys.platform == "win32":
        try:
            disks = _windows_disks()
        except Exception as exc:
            log.warning("Could not list the drives: %s", exc)
            disks = []
    else:
        u = shutil.disk_usage("/")
        disks = [Disk("/", "root", "fixed", total_bytes=u.total, free_bytes=u.free, system=True)]
    return sorted(disks, key=lambda d: (not d.external, d.root))


def disk_for_path(path: str | Path, disks: list[Disk]) -> Disk | None:
    """The disk ``path`` is on (by drive letter), if it is in ``disks``."""
    drive = PureWindowsPath(str(path)).drive.upper()
    for d in disks:
        if d.letter.upper() == drive:
            return d
    return None


def find_disk(serial: str, disks: list[Disk]) -> Disk | None:
    """The disk with volume serial ``serial``, whatever its letter is now."""
    if not serial:
        return None
    return next((d for d in disks if d.serial == serial), None)


def move_to_disk(path: str | Path, disk: Disk, default_folder: str = "UHF_PLL_data") -> str:
    """``path`` on ``disk``: same folders under the new letter (``D:\\a\\b`` -> ``E:\\a\\b``),
    or ``E:\\<default_folder>`` for a path that has no drive letter."""
    p = PureWindowsPath(str(path))
    if p.drive and len(p.drive) == 2:
        return str(PureWindowsPath(disk.root, *p.parts[1:]))
    return str(PureWindowsPath(disk.root, default_folder))
