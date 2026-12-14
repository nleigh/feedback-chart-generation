"""Admit training from measured local memory and existing-server state."""

from __future__ import annotations

from src.agents.server_launch_guard import ensure_server_absent

GIB = 1024**3
MIN_RAM_BYTES = 20 * GIB
MIN_VRAM_BYTES = 12 * GIB


def require_training_headroom(accelerator: str) -> dict[str, int | str | None]:
    """Check RAM and, for CUDA training, the first visible device and local server.

    Call while holding the shared GPU reservation. This is an admission snapshot,
    not a reservation of physical memory or a guarantee against later pressure.
    CUDA's device-zero query respects CUDA_VISIBLE_DEVICES and may create a context.
    """
    if accelerator not in {"cpu", "gpu"}:
        raise ValueError("Training headroom requires a resolved cpu or gpu accelerator")
    import psutil

    available = psutil.virtual_memory().available
    if isinstance(available, bool) or not isinstance(available, int) or available < 0:
        raise RuntimeError("Cannot establish available system RAM")
    if available < MIN_RAM_BYTES:
        raise RuntimeError(
            f"Insufficient training RAM: {available / GIB:.2f} GiB available; "
            f"{MIN_RAM_BYTES / GIB:.0f} GiB required"
        )
    free_vram = None
    if accelerator == "gpu":
        ensure_server_absent(8080)
        import torch

        try:
            free_vram, total = torch.cuda.mem_get_info(0)
        except Exception as error:
            raise RuntimeError(
                "Cannot establish training CUDA memory headroom"
            ) from error
        if (
            isinstance(free_vram, bool)
            or not isinstance(free_vram, int)
            or isinstance(total, bool)
            or not isinstance(total, int)
            or not 0 <= free_vram <= total
        ):
            raise RuntimeError("Invalid training CUDA memory measurement")
        if free_vram < MIN_VRAM_BYTES:
            raise RuntimeError(
                f"Insufficient training VRAM: {free_vram / GIB:.2f} GiB available; "
                f"{MIN_VRAM_BYTES / GIB:.0f} GiB required"
            )
    return {
        "policy": "training-headroom-v1",
        "accelerator": accelerator,
        "available_ram_bytes": available,
        "minimum_ram_bytes": MIN_RAM_BYTES,
        "available_vram_bytes": free_vram,
        "minimum_vram_bytes": MIN_VRAM_BYTES if accelerator == "gpu" else None,
        "cuda_visible_device": 0 if accelerator == "gpu" else None,
    }
