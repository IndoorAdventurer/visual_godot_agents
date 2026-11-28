"""
Async upload of visual observation blocks from shared memory to a CUDA device.

The blocks are registered as pinned host memory, so each upload is a DMA that
returns before the copy finishes. Call wait() before Godot may overwrite them.

Requires torch, an optional dependency of py_vga.
"""

import numpy as np
import torch


class CudaUpload:
    """Registers host blocks with CUDA and copies them into fresh tensors on `device`."""

    def __init__(self, device: str | torch.device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"obs_device must be a CUDA device, got {self.device}")
        self._cudart = torch.cuda.cudart()
        self._registered: list[int] = []
        self._done = torch.cuda.Event()
        self._pending = False

    def register(self, block: np.ndarray) -> None:
        """Pin a C-contiguous block for the lifetime of this object."""
        if not block.flags.c_contiguous:
            raise ValueError("block must be C-contiguous")
        ptr = block.ctypes.data
        err = self._cudart.cudaHostRegister(ptr, block.nbytes, 0)
        if err != self._cudart.cudaError.success:
            raise RuntimeError(f"cudaHostRegister failed: {self._cudart.cudaGetErrorString(err)}")
        self._registered.append(ptr)

    def upload(self, blocks: list[np.ndarray]) -> torch.Tensor:
        """Copy registered blocks into one new tensor, concatenated along dim 0."""
        first = blocks[0]
        rows = sum(b.shape[0] for b in blocks)
        with torch.cuda.device(self.device):
            out = torch.empty((rows, *first.shape[1:]), dtype=torch.uint8, device=self.device)
            lo = 0
            for b in blocks:
                hi = lo + b.shape[0]
                out[lo:hi].copy_(torch.from_numpy(b), non_blocking=True)
                lo = hi
            self._done.record()
        self._pending = True
        return out

    def wait(self) -> None:
        """Block until the last upload has finished reading the host blocks."""
        if self._pending:
            self._done.synchronize()
            self._pending = False

    def close(self) -> None:
        """Wait for pending copies, then unregister every block."""
        self.wait()
        for ptr in self._registered:
            self._cudart.cudaHostUnregister(ptr)
        self._registered.clear()
