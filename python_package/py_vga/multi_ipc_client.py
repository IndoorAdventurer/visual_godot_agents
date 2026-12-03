"""
MultiIPCClient — manages one or more IPCClient shards across N Godot processes.

For num_instances=1 the shard IPC name equals the base name; for N>1 shards are
named "<base_name>_0" … "<base_name>_{N-1}". Multi-instance (N>1) requires a
godot_binary since launching N Godot processes manually is not supported.

step() and reset() signal every shard first, then wait for each in turn, so the
shards run concurrently and the wait is set by the slowest. Results are merged in
shard order, so the output never depends on which shard finishes first: stepping is
deterministic whenever the envs themselves are. _merge() allocates a
fresh EnvState each call so callers own the returned arrays and can store them
safely without an extra copy.

With obs_device set, visual_obs is a torch uint8 tensor on that CUDA device,
uploaded straight from shared memory (py_vga.cuda_upload); requires torch.
"""

import atexit
from typing import Self
import numpy as np

from .ipc_client import IPCClient, EnvState, _as_message, _env_indices


class MultiIPCClient:
    """
    Unified client for one or more Godot instances.

    Presents the same connect() / step() / reset() / close() interface as IPCClient.
    Layout attributes (num_envs, visual_width, visual_height, visual_channels,
    visual_shape, scalar_obs_size, action_size, info_size, message_size) are populated after
    connect().
    """

    def __init__(
        self,
        name: str,
        num_envs: int,
        num_instances: int = 1,
        godot_binary: str | None = None,
        project_path: str | None = None,
        obs_width: int | None = None,
        obs_height: int | None = None,
        obs_channels: int | None = None,
        obs_output_size: int | None = None,
        obs_dispatch_width: int | None = None,
        obs_dispatch_height: int | None = None,
        step_rate_hz: int | None = None,
        extra_args: dict[str, str] | None = None,
        exchange_timeout: float | None = 60.0,
        obs_device: str | None = None,
    ):
        if num_envs % num_instances != 0:
            raise ValueError(
                f"num_envs ({num_envs}) must be divisible by num_instances ({num_instances})"
            )
        if num_instances > 1 and godot_binary is None:
            raise ValueError(
                "godot_binary is required when num_instances > 1; "
                "launching multiple Godot instances manually is not supported"
            )

        self._envs_per_shard = num_envs // num_instances

        # Single-instance keeps the bare name so it matches existing Godot scenes.
        if num_instances == 1:
            self._shards = [IPCClient(name, exchange_timeout)]
        else:
            self._shards = [
                IPCClient(f"{name}_{i}", exchange_timeout) for i in range(num_instances)
            ]

        self._upload = None
        if obs_device is not None:
            from .cuda_upload import CudaUpload  # local import: torch is an optional dependency
            self._upload = CudaUpload(obs_device)
        atexit.register(self.close)

        # Layout — populated on connect().
        self.num_envs        = num_envs
        self.visual_obs_size = 0
        self.visual_width    = 0
        self.visual_height   = 0
        self.visual_channels = 0
        self.visual_shape: tuple[int, ...] = ()
        self.scalar_obs_size = 0
        self.action_size     = 0
        self.info_size       = 0
        self.message_size    = 0

        if godot_binary is not None:
            for i, shard in enumerate(self._shards):
                shard.launch_godot(
                    godot_binary,
                    project_path=project_path,
                    num_envs=self._envs_per_shard,
                    obs_width=obs_width,
                    obs_height=obs_height,
                    obs_channels=obs_channels,
                    obs_output_size=obs_output_size,
                    obs_dispatch_width=obs_dispatch_width,
                    obs_dispatch_height=obs_dispatch_height,
                    step_rate_hz=step_rate_hz,
                    env_index_offset=i * self._envs_per_shard,
                    total_num_envs=num_envs,
                    extra_args=extra_args,
                )

    def connect(self) -> None:
        """Connect to all shards and read the layout. Call reset() before stepping."""
        for shard in self._shards:
            shard.connect()

        s0 = self._shards[0]
        self.visual_obs_size = s0.visual_obs_size
        self.visual_width    = s0.visual_width
        self.visual_height   = s0.visual_height
        self.visual_channels = s0.visual_channels
        self.visual_shape    = s0.visual_shape
        self.scalar_obs_size = s0.scalar_obs_size
        self.action_size     = s0.action_size
        self.info_size       = s0.info_size
        self.message_size    = s0.message_size

        if self._upload is not None:
            for shard in self._shards:
                self._upload.register(shard._state.visual_obs)

    def step(self, actions: np.ndarray) -> EnvState:
        """Fan out actions to all shards, wait for results, return a fresh combined state."""
        self._release_upload()
        n = self._envs_per_shard
        for i, shard in enumerate(self._shards):
            shard.send_step(actions[i * n:(i + 1) * n])
        return self._merge([shard.recv() for shard in self._shards])

    def send_message(
        self, data: bytes | np.ndarray, env_idx: int | np.ndarray | None = None
    ) -> None:
        """Queue a message for the selected envs; see IPCClient.send_message.
        env_idx indexes all envs across shards."""
        data = _as_message(data, self.message_size)
        idx = _env_indices(env_idx, self.num_envs)
        data = np.broadcast_to(data, (len(idx), self.message_size))
        n = self._envs_per_shard
        for i, shard in enumerate(self._shards):
            sel = (idx // n) == i
            if sel.any():
                shard.send_message(data[sel], idx[sel] - i * n)

    def reset(self, mask: np.ndarray | None = None) -> EnvState:
        """Force a reset on every shard, wait for results, return a fresh combined state."""
        self._release_upload()
        n = self._envs_per_shard
        for i, shard in enumerate(self._shards):
            shard.send_reset(None if mask is None else mask[i * n:(i + 1) * n])
        return self._merge([shard.recv() for shard in self._shards])

    def close(self) -> None:
        if self._upload is not None:
            self._upload.close()
            self._upload = None
        for shard in self._shards:
            shard.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _release_upload(self) -> None:
        """Wait for the last upload to finish reading shared memory."""
        if self._upload is not None:
            self._upload.wait()

    def _merge(self, shard_states: list[EnvState]) -> EnvState:
        """Allocate a fresh EnvState and copy each shard's slice into it."""
        n = self._envs_per_shard
        if self._upload is not None:
            visual_obs = self._upload.upload([s.visual_obs for s in shard_states])
        else:
            visual_obs = np.empty((self.num_envs, *self.visual_shape), dtype=np.uint8)
        state = EnvState(
            visual_obs= visual_obs,
            scalar_obs= np.empty((self.num_envs, self.scalar_obs_size), dtype=np.uint8),
            rewards=    np.empty((self.num_envs,), dtype=np.float32),
            terminated= np.empty((self.num_envs,), dtype=np.uint8),
            truncated=  np.empty((self.num_envs,), dtype=np.uint8),
            info=       np.empty((self.num_envs, self.info_size), dtype=np.uint8),
        )
        for i, s in enumerate(shard_states):
            lo, hi = i * n, (i + 1) * n
            if self._upload is None:
                state.visual_obs[lo:hi] = s.visual_obs
            state.scalar_obs[lo:hi] = s.scalar_obs
            state.rewards[lo:hi]    = s.rewards
            state.terminated[lo:hi] = s.terminated
            state.truncated[lo:hi]  = s.truncated
            state.info[lo:hi]       = s.info
        return state