"""Stop a tool when the cw process that started it is gone.

cw cannot run cleanup after SIGKILL. This watcher holds the read end of a pipe
whose write end stays in cw. The kernel closes that write end when cw dies, so
the watcher then kills the tool's process group, including programs the adapter
started.

    python watch_parent.py <tool-pid> <pipe-fd>
"""
import os
import select
import signal
import sys


def _group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main():
    tool_pid = int(sys.argv[1])
    death_fd = int(sys.argv[2])
    while _group_alive(tool_pid):
        ready, _, _ = select.select([death_fd], [], [], 0.2)
        if not ready:
            continue
        try:
            data = os.read(death_fd, 16)
        except OSError:
            data = b""
        if data:
            continue
        try:
            os.killpg(tool_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return


if __name__ == "__main__":
    main()
