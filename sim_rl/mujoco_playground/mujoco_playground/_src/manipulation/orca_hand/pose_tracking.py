"""ORCA hand pose tracking tasks for PPO and DexMV prior smoke tests."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.orca_hand import base as orca_base
from mujoco_playground._src.manipulation.orca_hand import orca_hand_constants as consts


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.01,
      action_scale=0.12,
      action_repeat=1,
      episode_length=240,
      early_termination=True,
      history_len=1,
      impl="jax",
      nconmax=8,
      njmax=32,
      noise_config=config_dict.create(
          level=0.2,
          scales=config_dict.create(joint_pos=0.01, joint_vel=0.02),
      ),
      prior_config=config_dict.create(
          enabled=False,
          dataset_path="",
          ctrl_key="orca_prior_ctrl",
          loop=False,
          random_start=False,
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              pose_track=8.0,
              velocity=0.05,
              action_rate=-0.02,
              action_magnitude=-0.002,
              ctrl_limit=-0.05,
              termination=-20.0,
          ),
          pose_sigma=0.35,
      ),
  )


def default_config_dexmv_prior() -> config_dict.ConfigDict:
  cfg = default_config()
  project_root = Path(__file__).resolve().parents[7]
  cfg.prior_config.enabled = True
  cfg.prior_config.dataset_path = str(
      project_root / "artifacts" / "ppo_bridge" / "demo_dataset_orca_direct.npz"
  )
  cfg.prior_config.ctrl_key = "orca_prior_ctrl"
  cfg.prior_config.loop = False
  cfg.action_scale = 0.18
  cfg.reward_config.scales.pose_track = 10.0
  return cfg


class OrcaHandPoseTrack(orca_base.OrcaHandEnv):
  """Train a policy to control ORCA hand joint-position targets."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      xml_path: Optional[str] = None,
  ):
    super().__init__(
        xml_path=xml_path or consts.RIGHT_MJX_POSE_XML.as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

  def _post_init(self) -> None:
    self._hand_qids = mjx_env.get_qpos_ids(self.mj_model, consts.CONTROL_JOINT_NAMES)
    self._hand_dqids = mjx_env.get_qvel_ids(self.mj_model, consts.CONTROL_JOINT_NAMES)
    self._lowers, self._uppers = self.mj_model.actuator_ctrlrange.T
    self._init_q = jp.array(self.mj_model.qpos0)
    self._default_ctrl = jp.clip(jp.zeros(self.mjx_model.nu), self._lowers, self._uppers)
    self._prior_ctrl = self._load_prior_ctrl()
    self._prior_len = int(self._prior_ctrl.shape[0])
    self._obs_frame_size = consts.NU * 5 + 2

  def _load_prior_ctrl(self) -> jax.Array:
    prior_cfg = self._config.prior_config
    if prior_cfg.enabled:
      dataset_path = Path(prior_cfg.dataset_path).expanduser()
      if not dataset_path.exists():
        raise FileNotFoundError(
            f"ORCA DexMV prior dataset not found: {dataset_path}. "
            "Run scripts/retarget_dexmv_video_to_orca_prior.py first."
        )
      with np.load(dataset_path, allow_pickle=True) as data:
        if prior_cfg.ctrl_key not in data:
          raise KeyError(
              f"Dataset {dataset_path} does not contain key "
              f"{prior_cfg.ctrl_key!r}. Available keys: {list(data.keys())}"
          )
        prior = np.asarray(data[prior_cfg.ctrl_key], dtype=np.float32)
    else:
      close = np.array([
          0.0, 0.0, 0.55, 0.75, 0.0, 0.62, 0.82, 0.0, 0.65,
          0.85, 0.0, 0.62, 0.82, 0.10, 0.45, 0.55, 0.70,
      ], dtype=np.float32)
      open_pose = np.zeros_like(close)
      alpha = np.linspace(0.0, 1.0, 120, dtype=np.float32)[:, None]
      prior = open_pose[None, :] * (1.0 - alpha) + close[None, :] * alpha

    if prior.ndim != 2 or prior.shape[1] != self.mjx_model.nu:
      raise ValueError(
          f"Expected prior control shape [T, {self.mjx_model.nu}], got {prior.shape}."
      )
    prior = np.clip(prior, np.asarray(self._lowers), np.asarray(self._uppers))
    return jp.asarray(prior)

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, start_rng, noise_rng = jax.random.split(rng, 3)
    if self._config.prior_config.random_start:
      start_step = jax.random.randint(start_rng, (), 0, self._prior_len)
    else:
      start_step = jp.array(0, dtype=jp.int32)
    target_ctrl = self._prior_at(start_step)
    q_noise = (
        jax.random.normal(noise_rng, (consts.NU,))
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_pos
    )
    qpos = self._init_q.at[self._hand_qids].set(
        jp.clip(target_ctrl + q_noise, self._lowers, self._uppers)
    )
    data = mjx_env.make_data(
        self._mj_model,
        qpos=qpos,
        qvel=jp.zeros(self.mjx_model.nv),
        ctrl=target_ctrl,
        impl=self._mjx_model.impl.value,
        nconmax=self._config.nconmax,
        njmax=self._config.njmax,
    )
    info = {
        "rng": rng,
        "step": start_step,
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "target_ctrl": target_ctrl,
    }
    metrics = {}
    for key in self._config.reward_config.scales.keys():
      metrics[f"reward/{key}"] = jp.zeros(())
    metrics["diagnostic/pose_error"] = jp.zeros(())
    metrics["diagnostic/prior_step"] = start_step.astype(jp.float32)

    obs_history = jp.zeros(self._config.history_len * self._obs_frame_size)
    obs = self._get_obs(data, info, obs_history)
    reward, done = jp.zeros(2)
    return mjx_env.State(data, obs, reward, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    next_step = state.info["step"] + 1
    target_ctrl = self._prior_at(next_step)
    if self._config.prior_config.enabled:
      motor_targets = target_ctrl + action * self._config.action_scale
    else:
      motor_targets = state.data.ctrl + action * self._config.action_scale
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)

    data = mjx_env.step(
        self.mjx_model, state.data, motor_targets, self.n_substeps
    )
    done = self._get_termination(data)
    state.info["target_ctrl"] = target_ctrl
    rewards = self._get_reward(data, action, state.info, done)
    rewards = {
        key: value * self._config.reward_config.scales[key]
        for key, value in rewards.items()
    }
    reward = sum(rewards.values()) * self.dt

    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action
    state.info["step"] = next_step
    for key, value in rewards.items():
      state.metrics[f"reward/{key}"] = value
    state.metrics["diagnostic/pose_error"] = self._pose_error(data, target_ctrl)
    state.metrics["diagnostic/prior_step"] = next_step.astype(jp.float32)

    obs = self._get_obs(data, state.info, state.obs["state"])
    return state.replace(
        data=data, obs=obs, reward=reward, done=done.astype(reward.dtype)
    )

  def _prior_at(self, step: jax.Array) -> jax.Array:
    if self._config.prior_config.loop:
      idx = jp.mod(step, self._prior_len)
    else:
      idx = jp.minimum(step, self._prior_len - 1)
    return self._prior_ctrl[idx]

  def _get_termination(self, data: mjx.Data) -> jax.Array:
    nonfinite = jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))
    return nonfinite.astype(jp.float32)

  def _get_obs(
      self,
      data: mjx.Data,
      info: dict[str, Any],
      obs_history: jax.Array,
  ) -> Dict[str, jax.Array]:
    q = data.qpos[self._hand_qids]
    qvel = data.qvel[self._hand_dqids]
    info["rng"], pos_rng, vel_rng = jax.random.split(info["rng"], 3)
    noisy_q = q + (
        jax.random.normal(pos_rng, q.shape)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_pos
    )
    noisy_qvel = qvel + (
        jax.random.normal(vel_rng, qvel.shape)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_vel
    )
    phase = 2.0 * jp.pi * info["step"].astype(jp.float32) / jp.maximum(self._prior_len, 1)
    frame = jp.concatenate([
        noisy_q,
        noisy_qvel,
        data.ctrl,
        info["target_ctrl"],
        info["last_act"],
        jp.array([jp.sin(phase), jp.cos(phase)]),
    ])
    obs_history = jp.roll(obs_history, frame.size)
    obs_history = obs_history.at[:frame.size].set(frame)
    privileged_state = jp.concatenate([
        frame,
        data.actuator_force,
        self._lowers,
        self._uppers,
    ])
    return {"state": obs_history, "privileged_state": privileged_state}

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      done: jax.Array,
  ) -> dict[str, jax.Array]:
    pose_error = self._pose_error(data, info["target_ctrl"])
    sigma = self._config.reward_config.pose_sigma
    lower_violation = jp.maximum(self._lowers - data.ctrl, 0.0)
    upper_violation = jp.maximum(data.ctrl - self._uppers, 0.0)
    return {
        "pose_track": jp.exp(-pose_error / sigma),
        "velocity": jp.linalg.norm(data.qvel[self._hand_dqids]),
        "action_rate": jp.mean(jp.square(action - info["last_act"])),
        "action_magnitude": jp.mean(jp.square(action)),
        "ctrl_limit": jp.sum(lower_violation + upper_violation),
        "termination": done,
    }

  def _pose_error(self, data: mjx.Data, target_ctrl: jax.Array) -> jax.Array:
    q = data.qpos[self._hand_qids]
    return jp.linalg.norm(q - target_ctrl) / jp.sqrt(q.size)


class OrcaHandDexMVResidualPoseTrack(OrcaHandPoseTrack):
  """ORCA pose tracking with DexMV-video prior plus PPO residual action."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config_dexmv_prior(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      xml_path: Optional[str] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides, xml_path=xml_path)
