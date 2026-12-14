from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux process groups")
def test_linux_owned_command_capture_and_timeout(tmp_path: Path) -> None:
    from src.orchestration.windows_command import run_owned_command

    output = tmp_path / "owned.log"
    result = run_owned_command(
        [sys.executable, "-c", "print('captured')"],
        stdout_path=output,
        max_stdout_bytes=128,
    )
    assert result.returncode == 0
    assert output.read_text().strip() == "captured"

    survivor = tmp_path / "survivor"
    child = "from pathlib import Path; import sys, time; time.sleep(2); Path(sys.argv[1]).touch()"
    parent = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); time.sleep(10)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        run_owned_command(
            [sys.executable, "-c", parent, child, str(survivor)],
            timeout_seconds=1,
        )
    time.sleep(2)
    assert not survivor.exists()
