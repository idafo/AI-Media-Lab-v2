"""Windows x64. A child cannot execute user code before its job is armed."""
import ctypes as c
from ctypes import wintypes as w
import _winapi
import os
import subprocess
import time

kernel = c.WinDLL("kernel32", use_last_error=True)
size = c.c_size_t


def api(name, result, *args):
    fn = getattr(kernel, name)
    fn.argtypes, fn.restype = args, result
    return fn


class Limits(c.Structure):
    _fields_ = [
        ("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
        ("ws_min", size), ("ws_max", size), ("active", w.DWORD),
        ("affinity", size), ("priority", w.DWORD), ("scheduling", w.DWORD),
        ("io", c.c_uint64 * 6), ("process_bytes", size), ("job_bytes", size),
        ("peak_process", size), ("peak_job", size)]


class Memory(c.Structure):
    _fields_ = [("length", w.DWORD), ("load", w.DWORD), ("total", c.c_uint64),
                ("available", c.c_uint64), ("rest", c.c_uint64 * 5)]


create_job = api("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
set_limits = api("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
get_limits = api("QueryInformationJobObject", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPVOID)
assign = api("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
resume = api("ResumeThread", w.DWORD, w.HANDLE)
memory = api("GlobalMemoryStatusEx", w.BOOL, w.LPVOID)
affinity = api("GetProcessAffinityMask", w.BOOL, w.HANDLE, w.LPVOID, w.LPVOID)
current = api("GetCurrentProcess", w.HANDLE)
in_job = api("IsProcessInJob", w.BOOL, w.HANDLE, w.HANDLE, w.LPVOID)
open_job = api("OpenJobObjectW", w.HANDLE, w.DWORD, w.BOOL, w.LPCWSTR)


def checked(ok):
    if not ok:
        raise c.WinError(c.get_last_error())
    return ok


def require_job():
    handle = checked(open_job(4, False, os.environ["AI_MEDIA_JOB"]))
    try:
        member = w.BOOL()
        checked(in_job(current(), handle, c.byref(member)))
        if not member.value:
            raise PermissionError("Worker outside supervisor job")
    finally:
        _winapi.CloseHandle(handle)


def available():
    state = Memory()
    state.length = c.sizeof(state)
    checked(memory(c.byref(state)))
    return state.available


def run_stage(command, env, threads, policy, log):
    if c.sizeof(size) != 8 or c.sizeof(Limits) != 144:
        raise RuntimeError("Expected Windows x64 job ABI")
    import uuid
    name = "Local\\AI-Media-" + uuid.uuid4().hex
    job = checked(create_job(None, name))
    process = thread = None
    try:
        limit = Limits()
        # ACTIVE_PROCESS | AFFINITY | PROCESS_MEMORY | JOB_MEMORY | KILL_ON_JOB_CLOSE
        limit.flags = 0x8 | 0x10 | 0x100 | 0x200 | 0x2000
        limit.active = 1
        limit.process_bytes = limit.job_bytes = policy["memory_limit_mib"] << 20
        cpus, system = size(), size()
        checked(affinity(current(), c.byref(cpus), c.byref(system)))
        slots = [1 << i for i in range(64) if cpus.value & (1 << i)]
        limit.affinity = sum(slots[:threads])
        checked(set_limits(job, 9, c.byref(limit), c.sizeof(limit)))
        reserve = policy["minimum_free_ram_mib"] << 20
        free = available()
        log("before", argv=command, free_bytes=free, affinity=limit.affinity,
            job_limit=limit.job_bytes, reserve=reserve)
        if free < reserve:
            raise MemoryError("Insufficient free RAM before launch")
        # Use a real process handle, no shell, no inherited handles.
        process, thread, pid, _ = _winapi.CreateProcess(
            command[0], subprocess.list2cmdline(command), None, None, False,
            subprocess.CREATE_NO_WINDOW | 0x4, dict(env, AI_MEDIA_JOB=name),
            None, subprocess.STARTUPINFO())
        checked(assign(job, process))
        if resume(thread) != 1:
            raise RuntimeError("Unable to resume suspended child safely")
        deadline = time.monotonic() + policy["stage_timeout_seconds"]
        while True:
            state = _winapi.WaitForSingleObject(process, policy["poll_ms"])
            info = Limits()
            checked(get_limits(job, 9, c.byref(info), c.sizeof(info), None))
            if available() < reserve or info.peak_job >= limit.job_bytes * .95:
                raise MemoryError(f"Critical RAM pressure, peak={info.peak_job}")
            if state == 0:
                code = _winapi.GetExitCodeProcess(process)
                log("exit", pid=pid, code=code, peak_bytes=info.peak_job)
                if code:
                    raise subprocess.CalledProcessError(code, command)
                return
            if state != 258:
                raise RuntimeError("Unexpected wait status")
            if time.monotonic() >= deadline:
                raise TimeoutError("Stage deadline exceeded")
    finally:
        try:
            if process and _winapi.WaitForSingleObject(process, 0) != 0:
                _winapi.TerminateProcess(process, 1)
                _winapi.WaitForSingleObject(process, 5000)
        finally:
            for handle in (job, thread, process):
                if handle:
                    _winapi.CloseHandle(handle)
