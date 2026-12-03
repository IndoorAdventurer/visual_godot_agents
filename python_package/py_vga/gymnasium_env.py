"""
GodotVectorEnv — gymnasium.vector.VectorEnv wrapper around MultiIPCClient.

Plug-and-play with gymnasium-compatible training loops that honour
metadata["autoreset_mode"]. Loops written against SAME_STEP autoreset — CleanRL's
PPO reference implementations among them — need their GAE masking adjusted: a done
flag here marks the TERMINAL observation, so the new episode begins on the next one.
All action encoding/decoding happens internally; callers work with native
gymnasium spaces throughout.

Supported action space types
-----------------------------
Box(dtype=*)      — raw dtype copy; action_size must equal flat_dim * itemsize
MultiDiscrete     — one uint8 per dimension; action_size must equal len(nvec)
Discrete          — single uint8; action_size must equal 1
"""

import numpy as np
import gymnasium
import gymnasium.spaces.utils as gym_utils
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space
from collections.abc import Sequence
from typing import Any

from .multi_ipc_client import MultiIPCClient


class GodotVectorEnv(gymnasium.vector.VectorEnv):
    """
    Wraps MultiIPCClient as a gymnasium VectorEnv.

    Observations are the visual uint8 (H, W, C) Box alone, or a Dict with "visual"
    plus one entry per scalar field when scalar_obs is given. H, W and C come from
    Godot's header. With a user obs_shader in Godot the visual Box is the raw bytes,
    (obs_output_size,); override _visual_space and _decode_visual to reinterpret
    them. With obs_device set, every observation leaf is a torch tensor on
    that device instead of a numpy array; rewards, flags and info stay numpy.

    The constructor blocks until Godot is ready. If godot_binary is None, Godot is
    not launched and the caller starts it by hand (only valid for num_instances=1).

    Autoreset is NEXT_STEP: a done flag arrives with the terminal observation, and
    the first observation of the new episode follows on the next step() with reward
    0.0 and both flags false.
    """

    # Subclasses extend this with {**GodotVectorEnv.metadata, ...}; __init__ gives
    # each instance its own copy, so in-place edits stay local to that instance.
    metadata = {"autoreset_mode": AutoresetMode.NEXT_STEP}
    autoreset_mode = AutoresetMode.NEXT_STEP

    def __init__(
        self,
        name: str,
        num_envs: int,
        action_space: gymnasium.Space,
        *,
        obs_width: int | None = None,
        obs_height: int | None = None,
        obs_channels: int | None = None,
        obs_output_size: int | None = None,
        obs_dispatch_width: int | None = None,
        obs_dispatch_height: int | None = None,
        scalar_obs: Sequence[tuple[str, gymnasium.spaces.Box]] = (),
        num_instances: int = 1,
        godot_binary: str | None = None,
        project_path: str | None = None,
        step_rate_hz: int | None = None,
        extra_args: dict[str, str] | None = None,
        exchange_timeout: float | None = 60.0,
        obs_device: str | None = None,
    ):
        """
        Args:
            name: IPC identifier; must match ipc_name on the Godot VGAMasterNode.
                With num_instances > 1 each shard gets a "<name>_<i>" suffix.
            num_envs: Total environments across all instances. Must divide evenly
                by num_instances.
            action_space: Per-environment Box, MultiDiscrete or Discrete.
            obs_width: Width in pixels of each env's visual observation. None
                keeps the scene's VGAMasterNode.obs_resolution.
            obs_height: Height in pixels of each env's visual observation. None
                keeps the scene's VGAMasterNode.obs_resolution.
            obs_channels: Channels per pixel, 1 to 4, kept from RGBA in order
                (3 = RGB). None keeps the scene's VGAMasterNode.obs_channels.
            obs_output_size: Bytes the scene's obs_shader writes per env. None
                keeps VGAMasterNode.obs_output_size.
            obs_dispatch_width: Threads the obs_shader is dispatched over in x.
                None keeps VGAMasterNode.obs_dispatch_size.
            obs_dispatch_height: Threads the obs_shader is dispatched over in y.
                None keeps VGAMasterNode.obs_dispatch_size.
            scalar_obs: The scalar block's fields as (name, 1-D Box) pairs, in
                the order Godot packs them; each is read as its Box's dtype.
                Empty means no scalar obs.
            num_instances: Godot processes to shard num_envs across. Requires
                godot_binary above 1.
            godot_binary: Godot executable to launch. None means the caller starts
                Godot itself, which is only valid for num_instances=1.
            project_path: Passed as --path; omit for an exported executable.
            step_rate_hz: Physics ticks per second; each step() advances the
                simulation by 1 / step_rate_hz seconds. None keeps the scene's
                VGAMasterNode.step_rate_hz.
            extra_args: Further key=value pairs forwarded to Godot, readable there
                via VGAMasterNode.get_user_args().
            exchange_timeout: Seconds step() and reset() wait for Godot before
                raising TimeoutError; None waits forever. A launched Godot that
                exits raises RuntimeError within about a second regardless.
            obs_device: CUDA device to return observations on, e.g. "cuda".
                Requires torch. None returns numpy arrays.
        """
        # gymnasium 1.x VectorEnv.__init__ takes no args; set required attributes directly.
        super().__init__()
        self.metadata = dict(self.metadata)
        self.num_envs = num_envs
        self.single_action_space = action_space
        self.action_space = batch_space(action_space, num_envs)

        self._scalar_dtype = _scalar_dtype(scalar_obs)
        self._action_dtype, self._action_flat_dim = _parse_action_space(action_space)

        self._client = MultiIPCClient(
            name,
            num_envs=num_envs,
            num_instances=num_instances,
            godot_binary=godot_binary,
            project_path=project_path,
            obs_width=obs_width,
            obs_height=obs_height,
            obs_channels=obs_channels,
            obs_output_size=obs_output_size,
            obs_dispatch_width=obs_dispatch_width,
            obs_dispatch_height=obs_dispatch_height,
            step_rate_hz=step_rate_hz,
            extra_args=extra_args,
            exchange_timeout=exchange_timeout,
            obs_device=obs_device,
        )
        self._scalar_to_device = None
        if obs_device is not None:
            import torch  # local import: torch is an optional dependency

            # Scalar fields are tiny, so a plain CPU decode and blocking upload suffices.
            self._scalar_to_device = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(obs_device)
        try:
            self._client.connect()
            self._validate_layout()
        except BaseException:
            self._client.close()
            raise

        observation_space = self._visual_space()
        if scalar_obs:
            observation_space = gymnasium.spaces.Dict(
                {"visual": observation_space, **dict(scalar_obs)}
            )
        self.single_observation_space = observation_space
        self.observation_space = batch_space(observation_space, num_envs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict]:
        """
        Reset every env. Messages queued with send_message() beforehand reach
        Godot before the reset.

        seed seeds self.np_random; Godot's own randomness is unaffected.
        options must be None or empty: none are supported, reset_mask included.
        """
        if options:
            raise ValueError(f"unsupported reset options: {sorted(options)}")
        super().reset(seed=seed)
        self._state = self._client.reset()
        return self._get_obs(), self._decode_info(self._state.info)

    def step(
        self, actions: np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, dict]:
        encoded = self._encode_actions(actions)
        self._state = self._client.step(encoded)
        return (
            self._get_obs(),
            self._state.rewards,
            self._state.terminated.astype(bool),
            self._state.truncated.astype(bool),
            self._decode_info(self._state.info),
        )

    def send_message(
        self, data: bytes | np.ndarray, env_idx: int | np.ndarray | None = None
    ) -> None:
        """
        Queue a message for the selected envs, delivered with the next step() or
        reset().

        env_idx is None (all envs), an int, an index array or a bool mask.
        data is uint8 or bytes: (message_size,) goes to every selected env,
        (k, message_size) gives one row per selected env. A second message to the
        same env before delivery replaces the first.
        """
        self._client.send_message(data, env_idx)

    def close(self) -> None:
        self._client.close()

    def _decode_info(self, data: np.ndarray) -> dict:
        """
        Turn the raw info block into the info dict returned by step() and reset().

        data is (num_envs, info_size) uint8, owned by the caller. The default
        returns {"data": data}, or {} when Godot reports no info. Override to
        interpret the bytes.
        """
        return {"data": data} if data.shape[1] else {}

    def _visual_space(self) -> gymnasium.Space:
        """
        The per-env space of the visual observation _decode_visual returns.
        Called once, after connecting. The default is a uint8 Box of the
        client's visual_shape.
        """
        return gymnasium.spaces.Box(0, 255, self._client.visual_shape, np.uint8)

    def _decode_visual(self, data: Any) -> Any:
        """
        Turn the visual block into the visual observation. data is
        (num_envs, *visual_shape) uint8, a numpy array or, with obs_device, a
        torch tensor. The default returns it unchanged.
        """
        return data

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> Any:
        visual = self._decode_visual(self._state.visual_obs)
        if self._scalar_dtype is None:
            return visual
        fields = self._state.scalar_obs.view(self._scalar_dtype)[:, 0]
        convert = self._scalar_to_device or (lambda a: a)
        return {
            "visual": visual,
            **{name: convert(fields[name]) for name in self._scalar_dtype.names},
        }

    def _encode_actions(self, actions: np.ndarray) -> np.ndarray:
        """Convert actions from the gymnasium action space dtype to uint8 bytes."""
        # View the flat per-env byte representation as uint8 for the IPC buffer.
        flat = actions.reshape(self.num_envs, self._action_flat_dim)
        if flat.dtype != self._action_dtype:
            flat = flat.astype(self._action_dtype)
        return flat.view(np.uint8).reshape(self.num_envs, -1)

    def _validate_layout(self) -> None:
        """
        Check num_envs, the scalar fields and the action space against Godot's
        header. Raises ValueError on any mismatch.
        """
        c = self._client

        if c.num_envs != self.num_envs:
            raise ValueError(
                f"num_envs mismatch: GodotVectorEnv was told {self.num_envs} "
                f"but Godot reports {c.num_envs}"
            )

        # Scalar obs (optional)
        if self._scalar_dtype is not None:
            if self._scalar_dtype.itemsize != c.scalar_obs_size:
                raise ValueError(
                    f"scalar obs size mismatch: fields take "
                    f"{self._scalar_dtype.itemsize} bytes, "
                    f"Godot reports {c.scalar_obs_size}"
                )

        # Actions: flat_dim * itemsize must equal the raw byte count per env
        expected_bytes = self._action_flat_dim * np.dtype(self._action_dtype).itemsize
        if expected_bytes != c.action_size:
            raise ValueError(
                f"action size mismatch: space implies {expected_bytes} bytes per env "
                f"({self._action_flat_dim} elements × "
                f"{np.dtype(self._action_dtype).itemsize} bytes), "
                f"Godot reports {c.action_size}"
            )


def _scalar_dtype(
    fields: Sequence[tuple[str, gymnasium.spaces.Box]],
) -> np.dtype | None:
    """Packed structured dtype for the scalar block, or None without fields."""
    if not fields:
        return None
    names = [name for name, _ in fields]
    if "visual" in names or len(set(names)) != len(names):
        raise ValueError(f"scalar field names must be unique and not 'visual': {names}")
    for name, box in fields:
        if not isinstance(box, gymnasium.spaces.Box) or len(box.shape) != 1:
            raise TypeError(f"scalar field {name!r} must be a 1-D Box, got {box}")
    return np.dtype([(name, box.dtype, box.shape) for name, box in fields])


def _parse_action_space(space: gymnasium.Space) -> tuple[np.dtype, int]:
    """
    Return (dtype, flat_element_count) for the given action space.

    The IPC buffer stores action_size bytes per env. For dtype d and flat_dim
    elements: action_size must equal flat_dim * d.itemsize.
    """
    if isinstance(space, gymnasium.spaces.Box):
        return np.dtype(space.dtype), gym_utils.flatdim(space)
    if isinstance(space, gymnasium.spaces.MultiDiscrete):
        _check_uint8_range(space, space.start, space.start + space.nvec - 1)
        return np.dtype(np.uint8), len(space.nvec)
    if isinstance(space, gymnasium.spaces.Discrete):
        _check_uint8_range(space, space.start, space.start + space.n - 1)
        return np.dtype(np.uint8), 1
    raise TypeError(
        f"Unsupported action space type {type(space).__name__}. "
        "Use Box, MultiDiscrete, or Discrete."
    )

def _check_uint8_range(space: gymnasium.Space, low: Any, high: Any) -> None:
    """Raise ValueError unless every value from low to high fits in a uint8."""
    if np.min(low) < 0 or np.max(high) > 255:
        raise ValueError(
            f"{space} has values outside 0..255; discrete actions are sent as uint8"
        )
