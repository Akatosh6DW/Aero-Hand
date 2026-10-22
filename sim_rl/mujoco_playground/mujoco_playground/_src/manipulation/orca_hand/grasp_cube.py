"""ORCA hand cube grasp task with DexMV residual PPO support."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.manipulation.orca_hand import base as orca_base
from mujoco_playground._src.manipulation.orca_hand import orca_hand_constants as consts


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.05,
      sim_dt=0.01,
      action_scale=[0.10] * consts.NU,
      action_repeat=1,
      episode_length=380,
      early_termination=True,
      history_len=1,
      impl="jax",
      nconmax=64,
      njmax=256,
      noise_config=config_dict.create(
          level=0.2,
          scales=config_dict.create(joint_pos=0.008, joint_vel=0.02, cube_pos=0.002),
      ),
      spawn_config=config_dict.create(
          cube_pos=[0.082, 0.026, 0.248],
          cube_jitter=[0.004, 0.004, 0.003],
          support_pos=[0.082, 0.026, 0.226],
          support_hidden_pos=[0.0, 0.0, -10.0],
      ),
      support_config=config_dict.create(
          release_after_sec=1.5,
          release_ramp_sec=0.25,
          force_release_after_sec=2.0,
      ),
      residual_prior=config_dict.create(
          enabled=False,
          dataset_path="",
          ctrl_key="orca_prior_ctrl",
          loop=False,
          residual_scale=1.0,
      ),
      reward_config=config_dict.create(
          scales=config_dict.create(
              proximity=6.0,
              contact=14.0,
              two_finger_contact=18.0,
              thumb_contact=12.0,
              closure=3.0,
              prior_pose=1.0,
              pre_release_grasp=28.0,
              post_release_survival=80.0,
              stable_hold=140.0,
              progressive_hold=70.0,
              cube_centering=12.0,
              low_speed=10.0,
              action_rate=-0.015,
              action_magnitude=-0.002,
              drop=-120.0,
              termination=-200.0,
          ),
          hold_success_sec=15.0,
          contact_distance=0.028,
          drop_z_margin=0.055,
      ),
  )


def default_config_dexmv_residual() -> config_dict.ConfigDict:
  cfg = default_config()
  project_root = Path(__file__).resolve().parents[7]
  cfg.residual_prior.enabled = True
  cfg.residual_prior.dataset_path = str(
      project_root / "artifacts" / "ppo_bridge" / "demo_dataset_orca_direct.npz"
  )
  cfg.residual_prior.ctrl_key = "orca_prior_ctrl"
  cfg.residual_prior.residual_scale = 3.0
  cfg.action_scale = [0.18] * consts.NU
  return cfg


class OrcaCubeGrasp(orca_base.OrcaHandEnv):
  """Cube grasp environment for ORCA hand proxy collision model."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      xml_path: Optional[str] = None,
  ):
    super().__init__(
        xml_path=xml_path or consts.RIGHT_MJX_GRASP_CUBE_XML.as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    self._post_init()

  def _post_init(self) -> None:
    self._hand_qids = mjx_env.get_qpos_ids(self.mj_model, consts.CONTROL_JOINT_NAMES)
    self._hand_dqids = mjx_env.get_qvel_ids(self.mj_model, consts.CONTROL_JOINT_NAMES)
    self._cube_qids = mjx_env.get_qpos_ids(self.mj_model, ["cube_freejoint"])
    self._cube_dqids = mjx_env.get_qvel_ids(self.mj_model, ["cube_freejoint"])
    self._lowers, self._uppers = self.mj_model.actuator_ctrlrange.T
    self._action_scale = jp.array(self._config.action_scale, dtype=jp.float32)
    self._init_q = jp.array(self.mj_model.qpos0)
    self._cube_body_id = int(self.mj_model.body("cube").id)
    self._cube_geom_id = int(self.mj_model.geom("cube").id)
    self._palm_body_id = int(self.mj_model.body("right_R-Carpals_8d1f1041").id)
    self._support_body_id = int(self.mj_model.body("cube_support").id)
    self._support_mocap_id = int(self.mj_model.body_mocapid[self._support_body_id])
    self._tip_body_ids = {
        finger: int(self.mj_model.body(body_name).id)
        for finger, body_name in consts.FINGERTIP_BODY_NAMES.items()
    }
    self._finger_contact_gids = self._build_finger_contact_gids()
    self._palm_gids = self._geom_ids_by_prefixes(["orca_palm_proxy"])
    self._spawn_pos = jp.array(self._config.spawn_config.cube_pos, dtype=jp.float32)
    self._spawn_z = self._spawn_pos[2]
    self._support_pos = jp.array(self._config.spawn_config.support_pos, dtype=jp.float32)
    self._support_hidden_pos = jp.array(
        self._config.spawn_config.support_hidden_pos, dtype=jp.float32
    )
    self._support_release_steps = max(
        1, int(np.round(self._config.support_config.release_after_sec / self.dt))
    )
    self._force_release_steps = max(
        self._support_release_steps,
        int(np.round(self._config.support_config.force_release_after_sec / self.dt)),
    )
    self._support_ramp_steps = max(
        1, int(np.round(self._config.support_config.release_ramp_sec / self.dt))
    )
    self._hold_success_steps = max(
        1, int(np.round(self._config.reward_config.hold_success_sec / self.dt))
    )
    self._prior_ctrl = self._load_prior_ctrl()
    self._prior_len = int(self._prior_ctrl.shape[0])
    self._obs_frame_size = consts.NU * 5 + 3 + 3 + 4 + 15 + 4

  def _geom_ids_by_prefixes(self, prefixes: list[str]) -> list[int]:
    ids = []
    for geom_id in range(self.mj_model.ngeom):
      name = mujoco.mj_id2name(
          self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
      ) or ""
      if any(name.startswith(prefix) for prefix in prefixes):
        ids.append(int(geom_id))
    return ids

  def _build_finger_contact_gids(self) -> dict[str, list[int]]:
    gids = {
        finger: self._geom_ids_by_prefixes(prefixes)
        for finger, prefixes in consts.FINGER_CONTACT_GEOM_PREFIXES.items()
    }
    missing = [finger for finger, ids in gids.items() if not ids]
    if missing:
      raise ValueError(f"Missing ORCA contact geoms for: {missing}")
    return gids

  def _load_prior_ctrl(self) -> jax.Array:
    prior_cfg = self._config.residual_prior
    if prior_cfg.enabled:
      dataset_path = Path(prior_cfg.dataset_path).expanduser()
      if not dataset_path.exists():
        raise FileNotFoundError(
            f"ORCA DexMV prior dataset not found: {dataset_path}. "
            "Run scripts/retarget_dexmv_video_to_orca_prior.py first."
        )
      with np.load(dataset_path, allow_pickle=True) as data:
        prior = np.asarray(data[prior_cfg.ctrl_key], dtype=np.float32)
    else:
      open_pose = np.clip(np.zeros(consts.NU, dtype=np.float32), np.asarray(self._lowers), np.asarray(self._uppers))
      close = np.array([
          0.0, 0.0, 0.95, 1.15, 0.0, 1.05, 1.22, 0.0, 1.10,
          1.28, 0.0, 1.05, 1.20, 0.18, 0.75, 0.95, 1.05,
      ], dtype=np.float32)
      close = np.clip(close, np.asarray(self._lowers), np.asarray(self._uppers))
      alpha = np.linspace(0.0, 1.0, 100, dtype=np.float32)[:, None]
      hold = np.repeat(close[None, :], 260, axis=0)
      prior = np.concatenate([
          open_pose[None, :] * (1.0 - alpha) + close[None, :] * alpha,
          hold,
      ], axis=0)
    if prior.ndim != 2 or prior.shape[1] != self.mjx_model.nu:
      raise ValueError(f"Expected prior shape [T, {self.mjx_model.nu}], got {prior.shape}")
    return jp.asarray(np.clip(prior, np.asarray(self._lowers), np.asarray(self._uppers)))

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, q_rng, cube_rng = jax.random.split(rng, 3)
    target_ctrl = self._prior_at(jp.array(0, dtype=jp.int32))
    q_noise = 0.01 * jax.random.normal(q_rng, (consts.NU,))
    qpos = self._init_q.at[self._hand_qids].set(
        jp.clip(target_ctrl + q_noise, self._lowers, self._uppers)
    )
    jitter = jax.random.uniform(
        cube_rng, (3,),
        minval=-jp.array(self._config.spawn_config.cube_jitter),
        maxval=jp.array(self._config.spawn_config.cube_jitter),
    )
    cube_pos = self._spawn_pos + jitter
    cube_qpos = jp.array([cube_pos[0], cube_pos[1], cube_pos[2], 1.0, 0.0, 0.0, 0.0])
    qpos = qpos.at[self._cube_qids].set(cube_qpos)

    data = mjx_env.make_data(
        self._mj_model,
        qpos=qpos,
        qvel=jp.zeros(self.mjx_model.nv),
        ctrl=target_ctrl,
        mocap_pos=self._support_pos,
        impl=self._mjx_model.impl.value,
        nconmax=self._config.nconmax,
        njmax=self._config.njmax,
    )
    info = {
        "rng": rng,
        "step": jp.array(0, dtype=jp.int32),
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "target_ctrl": target_ctrl,
        "support_released": jp.array(False),
        "support_timer": jp.array(0, dtype=jp.int32),
        "stable_hold_steps": jp.array(0, dtype=jp.int32),
        "cube_spawn_pos": cube_pos,
    }
    metrics = {}
    for key in self._config.reward_config.scales.keys():
      metrics[f"reward/{key}"] = jp.zeros(())
    for key in (
        "diagnostic/success",
        "diagnostic/hold_success",
        "diagnostic/hold_time_sec",
        "diagnostic/contact_count",
        "diagnostic/two_finger_contact",
        "diagnostic/thumb_contact",
        "diagnostic/drop",
        "diagnostic/support_released",
        "diagnostic/cube_z",
        "diagnostic/lift_height",
    ):
      metrics[key] = jp.zeros(())

    obs_history = jp.zeros(self._config.history_len * self._obs_frame_size)
    obs = self._get_obs(data, info, obs_history)
    reward, done = jp.zeros(2)
    return mjx_env.State(data, obs, reward, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    step = state.info["step"] + 1
    target_ctrl = self._prior_at(step)
    if self._config.residual_prior.enabled:
      motor_targets = target_ctrl + (
          action * self._action_scale * self._config.residual_prior.residual_scale
      )
    else:
      motor_targets = state.data.ctrl + action * self._action_scale
    motor_targets = jp.clip(motor_targets, self._lowers, self._uppers)

    support_timer = state.info["support_timer"] + 1
    support_released = jp.logical_or(
        state.info["support_released"],
        support_timer >= self._force_release_steps,
    )
    data = self._set_support_state(state.data, support_released, support_timer)
    data = mjx_env.step(self.mjx_model, data, motor_targets, self.n_substeps)

    contact_flags = self._get_contact_flags(data)
    contact_count = jp.sum(contact_flags)
    cube_pos = self._cube_pos(data)
    cube_vel = self._cube_vel(data)
    cube_above = cube_pos[2] > (state.info["cube_spawn_pos"][2] - 0.012)
    slow = jp.linalg.norm(cube_vel) < 0.18
    stable_now = support_released & cube_above & (contact_count >= 2.0) & slow
    stable_hold_steps = jp.where(
        stable_now, state.info["stable_hold_steps"] + 1, jp.array(0, dtype=jp.int32)
    )
    done = self._get_termination(data, state.info["cube_spawn_pos"], support_timer)

    info = state.info
    info["step"] = step
    info["target_ctrl"] = target_ctrl
    info["support_timer"] = support_timer
    info["support_released"] = support_released
    info["stable_hold_steps"] = stable_hold_steps

    rewards = self._get_reward(
        data, action, info, contact_flags, stable_hold_steps, done
    )
    scaled_rewards = {
        key: value * self._config.reward_config.scales[key]
        for key, value in rewards.items()
    }
    reward = sum(scaled_rewards.values()) * self.dt

    info["last_last_act"] = info["last_act"]
    info["last_act"] = action
    for key, value in scaled_rewards.items():
      state.metrics[f"reward/{key}"] = value
    state.metrics.update(
        self._get_diagnostics(data, info, contact_flags, stable_hold_steps, done)
    )

    obs = self._get_obs(data, info, state.obs["state"])
    return state.replace(
        data=data,
        obs=obs,
        reward=reward,
        done=done.astype(reward.dtype),
    )

  def _prior_at(self, step: jax.Array) -> jax.Array:
    if self._config.residual_prior.loop:
      idx = jp.mod(step, self._prior_len)
    else:
      idx = jp.minimum(step, self._prior_len - 1)
    return self._prior_ctrl[idx]

  def _set_support_state(
      self, data: mjx.Data, support_released: jax.Array, support_timer: jax.Array
  ) -> mjx.Data:
    elapsed = jp.clip(
        (support_timer - self._support_release_steps).astype(jp.float32),
        0.0,
        float(self._support_ramp_steps),
    )
    alpha = elapsed / float(self._support_ramp_steps)
    ramp_pos = self._support_pos.at[2].set(self._support_pos[2] - 0.055 * alpha)
    support_pos = jp.where(support_released, self._support_hidden_pos, ramp_pos)
    return data.replace(
        mocap_pos=data.mocap_pos.at[self._support_mocap_id].set(support_pos)
    )

  def _get_termination(
      self, data: mjx.Data, cube_spawn_pos: jax.Array, support_timer: jax.Array
  ) -> jax.Array:
    del support_timer
    cube_z = self._cube_pos(data)[2]
    drop_z = cube_spawn_pos[2] - self._config.reward_config.drop_z_margin
    nonfinite = jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))
    return (cube_z < drop_z) | nonfinite

  def _cube_pos(self, data: mjx.Data) -> jax.Array:
    return data.xpos[self._cube_body_id]

  def _cube_quat(self, data: mjx.Data) -> jax.Array:
    return data.qpos[self._cube_qids][3:7]

  def _cube_vel(self, data: mjx.Data) -> jax.Array:
    return data.qvel[self._cube_dqids][:3]

  def _tip_positions(self, data: mjx.Data) -> jax.Array:
    return jp.stack([
        data.xpos[self._tip_body_ids["thumb"]],
        data.xpos[self._tip_body_ids["index"]],
        data.xpos[self._tip_body_ids["middle"]],
        data.xpos[self._tip_body_ids["ring"]],
        data.xpos[self._tip_body_ids["pinky"]],
    ])

  def _has_cube_contact(self, data: mjx.Data, geom_ids: list[int]) -> jax.Array:
    contact = data.contact
    active = contact.dist < 0.0015
    hit = jp.array(False)
    for gid in geom_ids:
      g0 = (contact.geom[:, 0] == gid) & (contact.geom[:, 1] == self._cube_geom_id)
      g1 = (contact.geom[:, 1] == gid) & (contact.geom[:, 0] == self._cube_geom_id)
      hit = hit | jp.any((g0 | g1) & active)
    return hit.astype(jp.float32)

  def _get_contact_flags(self, data: mjx.Data) -> jax.Array:
    return jp.array([
        self._has_cube_contact(data, self._finger_contact_gids["thumb"]),
        self._has_cube_contact(data, self._finger_contact_gids["index"]),
        self._has_cube_contact(data, self._finger_contact_gids["middle"]),
        self._has_cube_contact(data, self._finger_contact_gids["ring"]),
        self._has_cube_contact(data, self._finger_contact_gids["pinky"]),
    ], dtype=jp.float32)

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any], obs_history: jax.Array
  ) -> Dict[str, jax.Array]:
    q = data.qpos[self._hand_qids]
    qvel = data.qvel[self._hand_dqids]
    info["rng"], q_rng, v_rng, cube_rng = jax.random.split(info["rng"], 4)
    noisy_q = q + (
        jax.random.normal(q_rng, q.shape)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_pos
    )
    noisy_qvel = qvel + (
        jax.random.normal(v_rng, qvel.shape)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_vel
    )
    cube_pos = self._cube_pos(data) + (
        jax.random.normal(cube_rng, (3,))
        * self._config.noise_config.level
        * self._config.noise_config.scales.cube_pos
    )
    palm_pos = data.xpos[self._palm_body_id]
    tip_to_cube = (self._tip_positions(data) - cube_pos[None, :]).reshape(-1)
    phase = 2.0 * jp.pi * info["step"].astype(jp.float32) / jp.maximum(self._prior_len, 1)
    release_progress = jp.clip(
        info["support_timer"].astype(jp.float32) / float(max(self._force_release_steps, 1)),
        0.0,
        1.0,
    )
    hold_time = info["stable_hold_steps"].astype(jp.float32) * self.dt
    frame = jp.concatenate([
        noisy_q,
        noisy_qvel,
        data.ctrl,
        info["target_ctrl"],
        info["last_act"],
        cube_pos - palm_pos,
        self._cube_vel(data),
        self._cube_quat(data),
        tip_to_cube,
        jp.array([jp.sin(phase), jp.cos(phase), release_progress, hold_time]),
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
      contact_flags: jax.Array,
      stable_hold_steps: jax.Array,
      done: jax.Array,
  ) -> dict[str, jax.Array]:
    q = data.qpos[self._hand_qids]
    cube_pos = self._cube_pos(data)
    cube_vel = self._cube_vel(data)
    tips = self._tip_positions(data)
    dists = jp.linalg.norm(tips - cube_pos[None, :], axis=1)
    proximity = jp.mean(jp.exp(-dists / self._config.reward_config.contact_distance))
    contact_count = jp.sum(contact_flags)
    thumb_contact = contact_flags[0]
    two_finger = (contact_count >= 2.0).astype(jp.float32)
    contact_score = contact_count / 5.0
    closure_ids = jp.array([2, 3, 5, 6, 8, 9, 11, 12, 15, 16])
    closure = jp.mean(jp.clip((q[closure_ids] + 0.1) / 1.5, 0.0, 1.0))
    pose_error = jp.linalg.norm(q - info["target_ctrl"]) / jp.sqrt(q.size)
    prior_pose = jp.exp(-pose_error / 0.45)
    support_released = info["support_released"].astype(jp.float32)
    pre_gate = 1.0 - support_released
    post_gate = support_released
    cube_above = (cube_pos[2] > (info["cube_spawn_pos"][2] - 0.012)).astype(jp.float32)
    xy_err = jp.linalg.norm((cube_pos - info["cube_spawn_pos"])[:2])
    low_speed = jp.exp(-jp.linalg.norm(cube_vel) / 0.18)
    contact_gate = jp.clip(contact_count / 2.0, 0.0, 1.0)
    stable = cube_above * low_speed * contact_gate * jp.exp(-xy_err / 0.045)
    progress = jp.clip(
        stable_hold_steps.astype(jp.float32) / float(self._hold_success_steps),
        0.0,
        1.0,
    )
    dropped = done.astype(jp.float32)
    return {
        "proximity": proximity,
        "contact": contact_score,
        "two_finger_contact": two_finger,
        "thumb_contact": thumb_contact,
        "closure": closure,
        "prior_pose": prior_pose,
        "pre_release_grasp": pre_gate * two_finger * (0.5 + 0.5 * thumb_contact),
        "post_release_survival": post_gate * cube_above,
        "stable_hold": post_gate * stable,
        "progressive_hold": post_gate * progress,
        "cube_centering": jp.exp(-xy_err / 0.04),
        "low_speed": low_speed,
        "action_rate": jp.mean(jp.square(action - info["last_act"])),
        "action_magnitude": jp.mean(jp.square(action)),
        "drop": dropped,
        "termination": done.astype(jp.float32),
    }

  def _get_diagnostics(
      self,
      data: mjx.Data,
      info: dict[str, Any],
      contact_flags: jax.Array,
      stable_hold_steps: jax.Array,
      done: jax.Array,
  ) -> dict[str, jax.Array]:
    cube_pos = self._cube_pos(data)
    contact_count = jp.sum(contact_flags)
    hold_time = stable_hold_steps.astype(jp.float32) * self.dt
    hold_success = (stable_hold_steps >= self._hold_success_steps).astype(jp.float32)
    two_finger = (contact_count >= 2.0).astype(jp.float32)
    thumb_contact = contact_flags[0]
    lift_height = cube_pos[2] - info["cube_spawn_pos"][2]
    return {
        "diagnostic/success": hold_success,
        "diagnostic/hold_success": hold_success,
        "diagnostic/hold_time_sec": hold_time,
        "diagnostic/contact_count": contact_count,
        "diagnostic/two_finger_contact": two_finger,
        "diagnostic/thumb_contact": thumb_contact,
        "diagnostic/drop": done.astype(jp.float32),
        "diagnostic/support_released": info["support_released"].astype(jp.float32),
        "diagnostic/cube_z": cube_pos[2],
        "diagnostic/lift_height": lift_height,
    }


class OrcaCubeGraspDexMVResidual(OrcaCubeGrasp):
  """ORCA cube grasp using DexMV video prior plus PPO residual action."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config_dexmv_residual(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
      xml_path: Optional[str] = None,
  ):
    super().__init__(config=config, config_overrides=config_overrides, xml_path=xml_path)
