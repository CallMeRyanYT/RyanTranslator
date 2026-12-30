"""Runtime device budgets, in MiB. No utilization caps."""

import ctypes
import threading
from contextlib import suppress

# Only one native model is being allocated at any time.
allocation = threading.RLock()


def free_mib():
    with suppress(AttributeError, OSError):
        dll = ctypes.WinDLL("cudart64_12.dll")
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        if dll.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            return free.value // 1048576
    return 0


def layers(free: int, reserve=0):
    # 36 Q4_K_M blocks, KV and graph workspace plus a margin for Windows.
    return max(0, min(36, (free - 970 - reserve) // 72))


def speech_precision(free: int, preset: str):
    fp16 = 2850 if preset == "large-v3-turbo" else 4650
    return "float16" if free >= fp16 else "int8_float16"
