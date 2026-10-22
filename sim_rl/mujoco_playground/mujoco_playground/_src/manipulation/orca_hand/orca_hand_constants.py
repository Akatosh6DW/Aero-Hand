"""Constants for ORCA hand models."""

from mujoco_playground._src import mjx_env


ROOT_PATH = mjx_env.ROOT_PATH / "manipulation" / "orca_hand"
XML_PATH = ROOT_PATH / "xmls"
ORCA_DESCRIPTION_PATH = XML_PATH / "orcahand_description"

RIGHT_SCENE_XML = ORCA_DESCRIPTION_PATH / "v2" / "scene_right.xml"
RIGHT_MJX_POSE_XML = ORCA_DESCRIPTION_PATH / "v2" / "scene_right_mjx_pose.xml"
RIGHT_MJX_GRASP_CUBE_XML = ORCA_DESCRIPTION_PATH / "v2" / "scene_right_mjx_grasp_cube.xml"
LEFT_SCENE_XML = ORCA_DESCRIPTION_PATH / "v2" / "scene_left.xml"
COMBINED_SCENE_XML = ORCA_DESCRIPTION_PATH / "v2" / "scene_combined.xml"

NQ = 17
NV = 17
NU = 17

# MuJoCo qpos/qvel order from the ORCA v2 right-hand MJCF body tree.
JOINT_NAMES = [
    "right_wrist",
    "right_t-cmc",
    "right_t-abd",
    "right_t-mcp",
    "right_t-pip",
    "right_i-abd",
    "right_i-mcp",
    "right_i-pip",
    "right_m-abd",
    "right_m-mcp",
    "right_m-pip",
    "right_r-abd",
    "right_r-mcp",
    "right_r-pip",
    "right_p-abd",
    "right_p-mcp",
    "right_p-pip",
]

# Actuator/control order from the ORCA v2 right-hand MJCF actuator block.
ACTUATOR_NAMES = [
    "right_wrist_actuator",
    "right_p-abd_actuator",
    "right_p-mcp_actuator",
    "right_p-pip_actuator",
    "right_r-abd_actuator",
    "right_r-mcp_actuator",
    "right_r-pip_actuator",
    "right_m-abd_actuator",
    "right_m-mcp_actuator",
    "right_m-pip_actuator",
    "right_i-abd_actuator",
    "right_i-mcp_actuator",
    "right_i-pip_actuator",
    "right_t-cmc_actuator",
    "right_t-abd_actuator",
    "right_t-mcp_actuator",
    "right_t-pip_actuator",
]

CONTROL_JOINT_NAMES = [
    "right_wrist",
    "right_p-abd",
    "right_p-mcp",
    "right_p-pip",
    "right_r-abd",
    "right_r-mcp",
    "right_r-pip",
    "right_m-abd",
    "right_m-mcp",
    "right_m-pip",
    "right_i-abd",
    "right_i-mcp",
    "right_i-pip",
    "right_t-cmc",
    "right_t-abd",
    "right_t-mcp",
    "right_t-pip",
]

FINGER_CONTROL_IDS = {
    "pinky": [1, 2, 3],
    "ring": [4, 5, 6],
    "middle": [7, 8, 9],
    "index": [10, 11, 12],
    "thumb": [13, 14, 15, 16],
}

FINGERTIP_BODY_NAMES = {
    "thumb": "right_T-DP_b7429e50",
    "index": "right_I-FingerTipAssembly_ec49c16c",
    "middle": "right_M-FingerTipAssembly_34afb748",
    "ring": "right_M-FingerTipAssembly_424a8e75",
    "pinky": "right_P-FingerTipAssembly_cd219176",
}

FINGER_CONTACT_GEOM_PREFIXES = {
    "thumb": ["orca_thumb_"],
    "index": ["orca_index_"],
    "middle": ["orca_middle_"],
    "ring": ["orca_ring_"],
    "pinky": ["orca_pinky_"],
}
