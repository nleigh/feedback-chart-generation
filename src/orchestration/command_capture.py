"""Private command helper; its caller must place this process in an owned job."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading


def main() -> int:
    """Capture bounded output; ownership and timeout belong to the supervisor."""
    config_path = Path(sys.argv[1])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    errors = []
    tail = bytearray()
    process = subprocess.Popen(
        config["command"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if config["merge_stderr"] else subprocess.PIPE,
        close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def stderr() -> None:
        try:
            while chunk := process.stderr.read(8192):
                tail.extend(chunk)
                del tail[: -config["stderr_bytes"]]
        except Exception:
            errors.append("stderr_capture_failed")
        finally:
            process.stderr.close()

    def stdout() -> None:
        output = None
        try:
            if config["stdout_path"] is not None:
                output = Path(config["stdout_path"]).open("xb")
            consumed = 0
            read = (
                process.stdout.read1 if config["stream_output"] else process.stdout.read
            )
            while chunk := read(65536):
                consumed += len(chunk)
                if consumed > config["max_stdout_bytes"]:
                    errors.append("stdout_limit_exceeded")
                    process.kill()
                    break
                if output is not None:
                    output.write(chunk)
                    if config["stream_output"]:
                        output.flush()
            if output is not None:
                output.flush()
                import os

                os.fsync(output.fileno())
        except Exception:
            errors.append("stdout_capture_failed")
            if process.poll() is None:
                process.kill()
        finally:
            process.stdout.close()
            if output is not None:
                output.close()

    readers = [threading.Thread(target=stdout)]
    if process.stderr is not None:
        readers.append(threading.Thread(target=stderr))
    for reader in readers:
        reader.start()
    code = process.wait()
    for reader in readers:
        reader.join()
    result = {
        "returncode": code,
        "stderr": tail.decode("utf-8", errors="replace"),
        "errors": errors,
    }
    (config_path.parent / "result.json").write_text(
        json.dumps(result), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
