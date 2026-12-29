"""Run the tests of every tool, each in the tool's own environment.

    .venv/bin/python conformance/tool_tests.py                      # every tool
    .venv/bin/python conformance/tool_tests.py pillow qpdf          # only these
    .venv/bin/python conformance/tool_tests.py --jobs 4             # four at a time
The tools have to be prepared first, with bin/cw add <tool>.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
import tempfile
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tests_of(tool):
    return os.path.join(ROOT, "providers", tool, "tests", "test_adapter.py")


def run(tool):
    """(tool, passed, seconds, everything the tests printed)"""
    env = os.path.join(ROOT, ".cw", "envs", tool)
    python = next((path for path in (os.path.join(env, "bin", "python"), os.path.join(env, "Scripts", "python.exe"))
                   if os.path.isfile(path)), None)
    if python is None:
        return tool, False, 0, f"{tool} is not prepared. Run: bin/cw add {tool}\n"
    print(f"… {tool}", flush=True)       # so that a log that ends early shows what was still running
    began = time.monotonic()
    # A file and not a pipe: a pipe would also wait for programs that a test left running.
    with tempfile.TemporaryFile() as log:
        done = subprocess.run([python, "-I", "-X", "utf8", tests_of(tool)], cwd=ROOT, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT)
        log.seek(0)
        output = log.read().decode("utf-8", "replace").replace("\r\n", "\n")
    return tool, done.returncode == 0, time.monotonic() - began, output


def main():
    parser = argparse.ArgumentParser(description="Run the tests of the tools in providers/.")
    parser.add_argument("tools", nargs="*", help="names from providers/; all of them if none is given")
    parser.add_argument("--jobs", type=int, default=1, help="how many tools to test at the same time")
    options = parser.parse_args()
    known = [tool for tool in sorted(os.listdir(os.path.join(ROOT, "providers"))) if os.path.isfile(tests_of(tool))]
    unknown = sorted(set(options.tools) - set(known))
    if unknown:
        parser.error(f"no tests for: {', '.join(unknown)}")
    # The biggest test files first: most of the slowest are among them, and should not be left for the end.
    tools = sorted(set(options.tools) or known, key=lambda tool: -os.path.getsize(tests_of(tool)))
    failed, fold = [], os.environ.get("GITHUB_ACTIONS") == "true"
    pool = ThreadPoolExecutor(max(1, options.jobs))
    try:
        for done in as_completed([pool.submit(run, tool) for tool in tools]):
            tool, passed, seconds, output = done.result()
            title = f"{'✓' if passed else '✗'} {tool} ({seconds:.0f} s)"
            print(f"::group::{title}\n{output}\n::endgroup::" if fold and passed else f"{title}\n{output}", flush=True)
            if not passed:
                failed.append(tool)
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"{len(tools) - len(failed)} passed · {len(failed)} failed" + "".join(f"\n  ✗ {tool}" for tool in sorted(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
