"""Small process-memory sampler for Windows and Linux (no psutil dependency)."""

import os
from pathlib import Path
import threading
from functools import lru_cache
import time


@lru_cache(maxsize=1)
def _windows_api():
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak_rss', 'rss', 'peak_paged', 'paged',
            'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile', 'private')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    return ctypes, Counters, kernel, psapi


def process_memory(pid=None):
    pid = os.getpid() if pid is None else pid
    if os.name == 'nt':
        ctypes, Counters, kernel, psapi = _windows_api()
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            return {}
        try:
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return {}
            return dict(rss_bytes=counters.rss, private_bytes=counters.private,
                        peak_rss_bytes=counters.peak_rss)
        finally:
            kernel.CloseHandle(handle)
    try:
        values = {}
        for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
            if ':' in line:
                key, value = line.split(':', 1)
                fields = value.split()
                if fields and fields[0].isdigit():
                    values[key] = int(fields[0])*1024
        return dict(rss_bytes=values.get('Rss', 0), pss_bytes=values.get('Pss', 0),
                    private_bytes=values.get('Private_Clean', 0)+values.get('Private_Dirty', 0))
    except (OSError, ValueError):
        return {}


class MemorySampler:
    def __init__(self, interval=.1):
        self.interval = interval
        self.pids = {os.getpid()}
        self.peak = {}
        self.by_pid = {}
        self._stop = threading.Event()
        self._thread = None

    def sample(self):
        total = {}
        for pid in self.pids.copy():
            sample = process_memory(pid)
            previous = self.by_pid.setdefault(pid, {})
            for key, value in sample.items():
                previous[key] = max(previous.get(key, 0), value)
            for key, value in sample.items():
                total[key] = total.get(key, 0)+value
        for key, value in total.items():
            self.peak[key] = max(self.peak.get(key, 0), value)

    def __enter__(self):
        def run():
            while not self._stop.wait(self.interval):
                self.sample()
        self.sample()
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join()
        self.sample()
