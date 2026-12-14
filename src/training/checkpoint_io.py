"""Local atomic checkpoint writes without a whole-checkpoint memory buffer."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

from pytorch_lightning.plugins.io import TorchCheckpointIO
import torch


class LocalStreamingCheckpointIO(TorchCheckpointIO):
    """Stream to a same-directory file and publish only a complete checkpoint."""

    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        path: str | Path,
        storage_options: Any | None = None,
    ) -> None:
        """Preserve the prior checkpoint if serialization or publication fails."""
        if storage_options is not None or "://" in str(path):
            raise ValueError("Streaming checkpoint IO supports local paths only")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".checkpoint-",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                torch.save(checkpoint, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
