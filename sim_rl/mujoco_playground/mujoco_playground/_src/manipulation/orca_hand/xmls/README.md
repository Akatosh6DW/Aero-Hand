# ORCA Hand Assets

This directory keeps the ORCA hand separate from the existing `aero_hand` and
`leap_hand` assets.

- `orcahand_description/v2`: active ORCA model used by PPO and DexMV bridge code.
- `orcahand_description/v1`: original extracted v1 model kept for reference.
- `orcahand_description/v2/scene_right.xml`: full visual/collision model.
- `orcahand_description/v2/scene_right_mjx_pose.xml`: MJX-friendly pose
  tracking model. It keeps the 17 joints and actuators but discards mesh geoms
  so PPO smoke tests compile quickly.
- PPO entry point: `mujoco_playground._src.manipulation.orca_hand`.
- DexMV entry point: `DexMV/hand_imitation/env/models/assets/orca_hand`
  links back to this same asset tree to avoid duplicating the mesh files.

For MJX compatibility, the v2 mesh/joint default `margin` attributes were
removed from the training copy. MuJoCo can load the original model with margins,
but MJX rejects mesh/plane margin-gap handling.
