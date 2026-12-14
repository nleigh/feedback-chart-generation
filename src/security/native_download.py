from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from typing import Any

from src.security.native_install import _verify_file

_WORKER = r"""
import pathlib, sys, urllib.request
from urllib.parse import urlparse
class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != 'https':
            raise ValueError('Non-HTTPS redirect refused')
        return super().redirect_request(req, fp, code, msg, headers, newurl)
url, target, size = sys.argv[1:]
if urlparse(url).scheme != 'https':
    raise ValueError('HTTPS required')
remaining = int(size)
request = urllib.request.Request(url, headers={'User-Agent': 'FeedBack-native-setup/1'})
with urllib.request.build_opener(HTTPSOnly()).open(request, timeout=15) as source:
    with pathlib.Path(target).open('xb') as output:
        while chunk := source.read(min(65536, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError('Download exceeds pinned size')
            output.write(chunk)
if remaining:
    raise ValueError('Truncated download')
"""


def download_archive(
    profile: dict[str, Any], target: Path, *, timeout: float = 120.0
) -> None:
    """Download in an owned child with bounded bytes and a running-process deadline.

    The direct child is killed and reaped on timeout before returning. OS process
    creation and reaping are not subject to a hard real-time guarantee. The caller
    owns the private target directory and removes incomplete downloads on failure.
    """
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Download timeout must be finite and positive")
    if target.exists():
        raise FileExistsError(target)
    try:
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _WORKER,
                profile["url"],
                str(target.absolute()),
                str(profile["archive_bytes"]),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Native download exceeded its deadline") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Native download failed or did not match its size") from exc
    _verify_file(target, profile["archive_bytes"], profile["archive_sha256"])
