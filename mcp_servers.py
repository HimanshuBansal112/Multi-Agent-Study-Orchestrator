import asyncio
import os
import signal
import subprocess
import time

from config import top

processes = []


def launch_server(server):
    kwargs = {
        "cwd": server["cwd"],
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "env": {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8:replace",
        },
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    p = subprocess.Popen(server["cmd"], **kwargs)
    processes.append(p)


def _kill_tree(p):
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(p.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def stop(timeout):
    alive = [p for p in processes if p.poll() is None]

    for p in alive:
        try:
            if os.name == "nt":
                p.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except OSError as e:
            if p.poll() is None:
                print(f"Could not signal PID {p.pid}: {e}")

    deadline = time.monotonic() + timeout
    for p in alive:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _kill_tree(p)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    processes[:] = [p for p in processes if p.poll() is None]


def start():
    SERVERS = [
        {
            "name": "Notes Maker",
            "cwd": os.path.join(top, "NotesMaker"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
        {
            "name": "Form Maker",
            "cwd": os.path.join(top, "QuestionMaker"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
        {
            "name": "Content Reader",
            "cwd": os.path.join(top, "Explainer"),
            "cmd": [os.path.join(top, ".venv", "Scripts", "python.exe"), "tools.py"],
        },
    ]

    for s in SERVERS:
        launch_server(s)


async def _is_port_open(port: int) -> bool:
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port), timeout=1.0
        )
        writer.close()
        await writer.wait_closed()
        return True
    except OSError, asyncio.TimeoutError:
        return False


async def wait_for_mcp_ports(ports: list[int], timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    pending = set(ports)
    while pending:
        for p in processes:
            if p.poll() is not None:
                raise RuntimeError(
                    f"MCP server PID {p.pid} exited early with code {p.returncode}."
                )
        for port in list(pending):
            if await _is_port_open(port):
                pending.discard(port)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for MCP server port(s): {sorted(pending)}"
                )
            await asyncio.sleep(0.5)
