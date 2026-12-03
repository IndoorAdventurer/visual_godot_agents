import ctypes
import mmap
import subprocess
import time
import posix_ipc
import numpy as np
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    import torch


@dataclass
class EnvState:
    """
    Numpy views into shared memory for all N environments.
    Arrays are updated in-place by Godot each step — copy explicitly if you
    need to retain values across a step() call.
    """
    visual_obs:  "np.ndarray | torch.Tensor"  # (N, *visual_shape)  uint8; tensor only from MultiIPCClient with obs_device
    scalar_obs:  np.ndarray   # (N, scalar_obs_size)  uint8
    rewards:     np.ndarray   # (N,)                  float32
    terminated:  np.ndarray   # (N,)                  uint8  — natural episode end
    truncated:   np.ndarray   # (N,)                  uint8  — artificial episode end
    info:        np.ndarray   # (N, info_size)        uint8


class _Header(ctypes.Structure):
    """Mirrors IPCController::Header in ipc_controller.h."""
    _fields_ = [
        ("num_envs",         ctypes.c_uint32),
        ("visual_obs_size",  ctypes.c_uint32),
        ("scalar_obs_size",  ctypes.c_uint32),
        ("action_size",      ctypes.c_uint32),
        ("visual_width",     ctypes.c_uint32),
        ("visual_height",    ctypes.c_uint32),
        ("visual_channels",  ctypes.c_uint32),
        ("info_size",        ctypes.c_uint32),
        ("message_size",     ctypes.c_uint32),
    ]

_HEADER_SIZE = ctypes.sizeof(_Header)

# Seconds between checks on Godot while waiting on env_ready.
_POLL_INTERVAL = 1.0


def _env_indices(env_idx: int | np.ndarray | None, num_envs: int) -> np.ndarray:
    """Resolve None (all), an int, an index array or a bool mask into unique env indices."""
    all_idx = np.arange(num_envs)
    idx = all_idx if env_idx is None else np.atleast_1d(all_idx[env_idx])
    if len(np.unique(idx)) != len(idx):
        raise ValueError(f"duplicate env indices in {env_idx}")
    return idx


def _as_message(data: bytes | np.ndarray, message_size: int) -> np.ndarray:
    """Check data is uint8 or bytes with a last dimension of message_size."""
    if message_size == 0:
        raise RuntimeError(
            "no message block: not connected yet, or Godot's _get_message_size() is 0"
        )
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = np.frombuffer(data, dtype=np.uint8)
    data = np.asarray(data)
    if data.dtype != np.uint8:
        raise TypeError(f"message dtype {data.dtype} != expected uint8")
    if data.ndim == 0 or data.shape[-1] != message_size:
        raise ValueError(f"message shape {data.shape} must end in message_size {message_size}")
    return data


class IPCClient:
    """
    Low-level Python client for the VGA IPC protocol.

    Python creates and owns the semaphores; Godot creates and owns the shared
    memory. On connect(), Python blocks on env_ready until Godot has written
    the layout header, then opens the shared memory that is guaranteed to exist
    by that point. No env is reset until the first reset().

    The EnvState returned by step() and reset() holds numpy views directly
    into the shared memory buffer — no per-step copies. The same EnvState
    instance is returned every call; its arrays are updated in-place by Godot
    between steps.

    step() and reset() raise TimeoutError after exchange_timeout seconds without
    a reply; any wait raises RuntimeError if the launched Godot exits.

    Usage:
    ```
    with IPCClient("my_env") as client:
        client.connect()
        state = client.reset()
        while True:
            actions = np.zeros((client.num_envs, client.action_size), dtype=np.uint8)
            state = client.step(actions)
    ```
    """

    def __init__(self, name: str, exchange_timeout: float | None = 60.0):
        self._name = name
        self._exchange_timeout = exchange_timeout
        self._closed = False
        self._process: subprocess.Popen | None = None

        # Pre-unlink any semaphores left by a previous crash, then create fresh.
        for sem_name in [f"/{name}_env_ready", f"/{name}_act_ready"]:
            try:
                posix_ipc.unlink_semaphore(sem_name)
            except posix_ipc.ExistentialError:
                pass

        self._env_ready = posix_ipc.Semaphore(
            f"/{name}_env_ready", posix_ipc.O_CREAT, initial_value=0
        )
        self._act_ready = posix_ipc.Semaphore(
            f"/{name}_act_ready", posix_ipc.O_CREAT, initial_value=0
        )
        self._mem: mmap.mmap | None = None

        # Layout dimensions — populated by _init_layout() on connect():
        self.num_envs:        int = 0
        self.visual_obs_size: int = 0
        self.visual_width:    int = 0
        self.visual_height:   int = 0
        self.visual_channels: int = 0
        self.visual_shape:    tuple[int, ...] = ()  # per env: (H, W, C), or (visual_obs_size,) with a user obs_shader
        self.scalar_obs_size: int = 0
        self.action_size:     int = 0
        self.info_size:       int = 0
        self.message_size:    int = 0

        self._state:       EnvState | None    = None
        self._actions_buf: np.ndarray | None  = None
        self._message_flags: np.ndarray | None = None
        self._messages_buf:  np.ndarray | None = None
        self._never_reset:   np.ndarray | None = None

    def launch_godot(
        self,
        godot_binary: str,
        project_path: str | None = None,
        num_envs: int | None = None,
        obs_width: int | None = None,
        obs_height: int | None = None,
        obs_channels: int | None = None,
        obs_output_size: int | None = None,
        obs_dispatch_width: int | None = None,
        obs_dispatch_height: int | None = None,
        step_rate_hz: int | None = None,
        env_index_offset: int | None = None,
        total_num_envs: int | None = None,
        extra_args: dict[str, str] | None = None,
    ) -> None:
        """
        Launch Godot as a subprocess and retain the handle for termination.

        Pass project_path to launch via the Godot editor binary; omit it to run
        a standalone exported executable directly. Either way, ipc_name is always
        forwarded so Godot connects to this client's shared memory region.

        VGAMasterNode property overrides (num_envs, obs_width, obs_height,
        obs_channels, obs_output_size, obs_dispatch_width, obs_dispatch_height,
        step_rate_hz) are only forwarded when not None — Godot
        falls back to whatever is set in the scene inspector otherwise.

        env_index_offset and total_num_envs place this process's envs among
        all processes of a run; Godot defaults them to 0 and num_envs.

        On headless systems (HPC/SLURM) the caller is responsible for providing
        a valid DISPLAY, e.g. by running the whole job under `xvfb-run -a`.
        """
        cmd = [godot_binary]
        if project_path is not None:
            cmd += ["--path", project_path]

        # ipc_name must always match this client's name.
        passthrough: dict[str, str] = {"ipc_name": self._name}
        if num_envs is not None:
            passthrough["num_envs"] = str(num_envs)
        if obs_width is not None:
            passthrough["obs_width"] = str(obs_width)
        if obs_height is not None:
            passthrough["obs_height"] = str(obs_height)
        if obs_channels is not None:
            passthrough["obs_channels"] = str(obs_channels)
        if obs_output_size is not None:
            passthrough["obs_output_size"] = str(obs_output_size)
        if obs_dispatch_width is not None:
            passthrough["obs_dispatch_width"] = str(obs_dispatch_width)
        if obs_dispatch_height is not None:
            passthrough["obs_dispatch_height"] = str(obs_dispatch_height)
        if step_rate_hz is not None:
            passthrough["step_rate_hz"] = str(step_rate_hz)
        if env_index_offset is not None:
            passthrough["env_index_offset"] = str(env_index_offset)
        if total_num_envs is not None:
            passthrough["total_num_envs"] = str(total_num_envs)
        if extra_args:
            passthrough.update(extra_args)

        cmd += ["--"] + [f"{k}={v}" for k, v in passthrough.items()]
        self._process = subprocess.Popen(cmd)

    def connect(self) -> None:
        """
        Block until Godot signals env_ready, open shared memory and read the
        layout. Call once, then reset() before stepping. Messages sent in
        between reach Godot before that first reset.
        """
        self._wait_env_ready(None)
        shm = posix_ipc.SharedMemory(f"/{self._name}")
        self._mem = mmap.mmap(shm.fd, shm.size)
        shm.close_fd()
        self._init_layout()
        self._never_reset = np.ones(self.num_envs, dtype=bool)

    def step(self, actions: np.ndarray) -> EnvState:
        """Write actions, signal Godot, wait for the next state, return it.
        Every env must have been reset at least once."""
        self.send_step(actions)
        return self.recv()

    def reset(self, mask: np.ndarray | None = None) -> EnvState:
        """Force a reset of the flagged envs (all of them when mask is None).

        The request is written into the terminated block — the same bytes Godot
        reads at the top of its next exchange to decide what to reset, used here
        in the opposite direction. Godot overwrites them with the post-reset
        episode state before this call returns.

        Costs one exchange: obs_0 only exists once Godot has rendered it. Actions
        are zeroed, since anything dispatched into the outgoing episode is wiped
        by the reset.
        """
        self.send_reset(mask)
        return self.recv()

    def send_step(self, actions: np.ndarray) -> None:
        """First half of step(): write actions and signal Godot. Follow with recv()."""
        if self._never_reset is None:
            raise RuntimeError("step() called before connect()")
        if self._never_reset.any():
            raise RuntimeError(
                f"step() called before envs {np.flatnonzero(self._never_reset).tolist()} "
                "were ever reset"
            )
        self._write_actions(actions)
        self._act_ready.release()

    def send_reset(self, mask: np.ndarray | None = None) -> None:
        """First half of reset(): flag the envs and signal Godot. Follow with recv()."""
        if self._state is None:
            raise RuntimeError("reset() called before connect()")

        if mask is None:
            self._state.terminated[:] = 1
        else:
            self._state.terminated[:] = np.asarray(mask, dtype=np.uint8)
        self._never_reset &= ~self._state.terminated.astype(bool)

        self._actions_buf[:] = 0
        self._act_ready.release()

    def recv(self) -> EnvState:
        """Second half of step() and reset(): wait for Godot's reply, return the state."""
        self._wait_env_ready(self._exchange_timeout)
        return self._state

    def send_message(
        self, data: bytes | np.ndarray, env_idx: int | np.ndarray | None = None
    ) -> None:
        """Queue a message for the selected envs, delivered with the next step() or reset().

        env_idx is None (all envs), an int, an index array or a bool mask.
        data is uint8 or bytes: (message_size,) goes to every selected env,
        (k, message_size) gives one row per selected env. A second message to the
        same env before delivery replaces the first.
        """
        data = _as_message(data, self.message_size)
        idx = _env_indices(env_idx, self.num_envs)
        self._messages_buf[idx] = data
        self._message_flags[idx] = 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._state = None
        self._actions_buf = None
        self._message_flags = None
        self._messages_buf = None
        self._never_reset = None
        if self._mem is not None:
            self._mem.close()
            self._mem = None
        self._env_ready.unlink()
        self._act_ready.unlink()
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _wait_env_ready(self, timeout: float | None) -> None:
        """Acquire env_ready, checking on Godot every _POLL_INTERVAL seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                self._env_ready.acquire(_POLL_INTERVAL)
                return
            except posix_ipc.BusyError:
                pass
            if self._process is not None:
                code = self._process.poll()
                if code is not None:
                    raise RuntimeError(f"Godot ({self._name}) exited with code {code}")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Godot ({self._name}) did not reply within {timeout} s")

    def _init_layout(self) -> None:
        """Parse header, compute offsets, and create shared-memory-backed numpy views."""
        header = _Header.from_buffer_copy(self._mem[:_HEADER_SIZE])
        self.num_envs        = header.num_envs
        self.visual_obs_size = header.visual_obs_size
        self.visual_width    = header.visual_width
        self.visual_height   = header.visual_height
        self.visual_channels = header.visual_channels
        self.visual_shape    = (
            (self.visual_height, self.visual_width, self.visual_channels)
            if self.visual_width else (self.visual_obs_size,)
        )
        self.scalar_obs_size = header.scalar_obs_size
        self.action_size     = header.action_size
        self.info_size       = header.info_size
        self.message_size    = header.message_size

        visual_obs_off    = _HEADER_SIZE
        scalar_obs_off    = visual_obs_off    + self.num_envs * self.visual_obs_size
        rewards_off       = scalar_obs_off    + self.num_envs * self.scalar_obs_size
        terminated_off    = rewards_off       + self.num_envs * 4  # float32
        truncated_off     = terminated_off    + self.num_envs      # uint8
        info_off          = truncated_off     + self.num_envs      # uint8
        message_flags_off = info_off          + self.num_envs * self.info_size
        messages_off      = message_flags_off + self.num_envs      # uint8
        actions_off       = messages_off      + self.num_envs * self.message_size

        view = lambda offset, dtype, shape: np.ndarray(shape=shape, dtype=dtype, buffer=self._mem, offset=offset)

        self._state = EnvState(
            visual_obs= view(visual_obs_off,  np.uint8,   (self.num_envs, *self.visual_shape)),
            scalar_obs= view(scalar_obs_off,  np.uint8,   (self.num_envs, self.scalar_obs_size)),
            rewards=    view(rewards_off,      np.float32, (self.num_envs,)),
            terminated= view(terminated_off,  np.uint8,   (self.num_envs,)),
            truncated=  view(truncated_off,    np.uint8,   (self.num_envs,)),
            info=       view(info_off,         np.uint8,   (self.num_envs, self.info_size)),
        )
        self._message_flags = view(message_flags_off, np.uint8, (self.num_envs,))
        self._messages_buf  = view(messages_off,      np.uint8, (self.num_envs, self.message_size))
        self._actions_buf   = view(actions_off,       np.uint8, (self.num_envs, self.action_size))

    def _write_actions(self, actions: np.ndarray) -> None:
        expected_shape = (self.num_envs, self.action_size)
        if actions.shape != expected_shape:
            raise ValueError(f"actions shape {actions.shape} != expected {expected_shape}")
        if actions.dtype != np.uint8:
            raise TypeError(f"actions dtype {actions.dtype} != expected uint8")
        self._actions_buf[:] = actions