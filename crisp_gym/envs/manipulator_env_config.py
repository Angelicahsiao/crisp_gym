"""General manipulator environment configs."""

import logging
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml
from crisp_py.camera.camera_config import CameraConfig
from crisp_py.gripper.gripper import GripperConfig
from crisp_py.robot.robot_config import FrankaConfig, RobotConfig, URConfig, make_robot_config
from crisp_py.sensors.sensor_config import SensorConfig
from crisp_py.utils.geometry import OrientationRepresentation

from crisp_gym.config.path import CRISP_CONFIG_PATH, find_config, list_configs_in_folder
from crisp_gym.util.gripper_mode import GripperMode, HomeGripper
from crisp_gym.util.safety import workspace_box


class ObservationKeys:
    """Standardized keys for observations in manipulator environments."""

    STATE_OBS = "observation.state"

    GRIPPER_OBS = STATE_OBS + ".gripper"
    JOINT_OBS = STATE_OBS + ".joints"
    CARTESIAN_OBS = STATE_OBS + ".cartesian"
    TARGET_OBS = STATE_OBS + ".target"
    EFFORT_OBS = STATE_OBS + ".effort"
    SENSOR_OBS = STATE_OBS + ".sensors"

    IMAGE_OBS = "observation.images"


ALLOWED_STATE_OBS_KEYS = {
    ObservationKeys.GRIPPER_OBS,
    ObservationKeys.JOINT_OBS,
    ObservationKeys.CARTESIAN_OBS,
    ObservationKeys.TARGET_OBS,
    ObservationKeys.EFFORT_OBS,
    ObservationKeys.SENSOR_OBS,
}


@dataclass(kw_only=True)
class ManipulatorEnvConfig(ABC):
    """Manipulator Gym Environment Configuration.

    This class serves as a base configuration for manipulator environments.
    It includes parameters for control frequency, robot configuration,
    gripper configuration, camera configurations, and control parameters.

    Attributes:
        control_frequency (float): The frequency at which the environment is controlled.
        robot_config (RobotConfig): Configuration for the robot.
        gripper_config (GripperConfig | None): Configuration for the gripper, if applicable.
        camera_configs (List[CameraConfig]): List of camera configurations.
        cartesian_control_param_config (Path | None): Path to the Cartesian control parameters configuration file.
        joint_control_param_config (Path | None): Path to the joint control parameters configuration file.
        gripper_threshold (float): Threshold for gripper actions.
        home_gripper (HomeGripper | str): What the gripper does once the arm reaches
            home ("open" | "closed" | "hold"). Applied after arrival, never during
            the trajectory.
        gripper_enabled (bool): Whether the gripper is enabled.
        max_episode_steps (int | None): Maximum number of steps per episode, if applicable.
    """

    control_frequency: float  # FIXME: This is not used if block=False. Remove?

    # === Core Configurations ===
    robot_config: RobotConfig
    gripper_config: GripperConfig | None
    camera_configs: List[CameraConfig]

    cartesian_control_param_config: Path | None
    joint_control_param_config: Path | None

    sensor_configs: List[SensorConfig] = field(default_factory=lambda: [])

    # Gripper specific configurations
    gripper_mode: GripperMode | str = GripperMode.ABSOLUTE_CONTINUOUS
    gripper_threshold: float = 0.1

    # What env.home() commands the gripper to do ONCE THE ARM HAS ARRIVED.
    #   open   - open at home (default; the end state homing has always left)
    #   closed - close at home
    #   hold   - leave the gripper wherever the episode ended
    # Never applied before or during the homing trajectory: the gripper reaches
    # its target in ~0.3 s (max_delta 0.1 at publish_frequency 30 Hz) while the
    # arm takes time_to_home (5 s default) to travel, so an open issued up front
    # drops whatever is held over the task area rather than at home.
    home_gripper: HomeGripper | str = HomeGripper.OPEN

    gripper_enabled: bool | None = None  # Deprecated, use gripper_mode instead
    gripper_continuous_control: bool | None = None  # Deprecated, use gripper_mode instead

    # Orientation representation
    orientation_representation: OrientationRepresentation = OrientationRepresentation.EULER

    use_relative_actions: bool = True

    # Max commanded joint speed (rad/s) for ManipulatorJointEnv. The per-step
    # target change is clamped to max_joint_speed / control_frequency, which
    # bounds both leader-transport glitches (a dropout/reconnect delivering one
    # huge delta) and, in absolute mode, how fast the arm converges on a
    # mismatched startup pose. None disables the limit.
    max_joint_speed: float | None = None

    # Absolute-mode startup guard for ManipulatorJointEnv (rad). On the first
    # step after reset, if any commanded joint differs from the measured joint
    # by more than this, raise instead of driving the arm to a pose the
    # operator may not expect. None disables the check. Ignored when
    # use_relative_actions is True (deltas cannot jump on the first step).
    max_startup_joint_offset: float | None = 0.15

    # Workspace box for the commanded TCP POSITION, in metres in the robot base
    # frame; None = unbounded (the default for all six). Cartesian control only.
    # 0.0 is a real bound. The default used to be min_z = 0.0 ("table height"),
    # but a bug read every bound as `value or inf`, so 0.0 meant "no bound" and
    # that floor never applied; the default is now None, i.e. the same
    # behaviour, stated honestly. A robot on a mobile base or a table edge can
    # legitimately reach below z = 0, so set a floor per rig, not here.
    min_x: None | float = None
    min_y: None | float = None
    min_z: None | float = None
    max_x: None | float = None
    max_y: None | float = None
    max_z: None | float = None

    # How far a new Cartesian TARGET may move from the previous target in one
    # env.step, in metres and degrees; None = no limit (the default). A longer
    # step keeps its direction and is cut to the limit, with a warning on the
    # first cut of each episode. Measured target-to-target, so it limits how
    # fast the command moves, not the target-minus-measured gap (the contact
    # force under impedance control). At 15 Hz, 0.03 m and 5 deg per step are
    # 0.45 m/s and 75 deg/s. Set in the deploy env YAMLs. Cartesian control
    # only; joint control has max_joint_speed.
    max_target_step_m: float | None = None
    max_target_step_deg: float | None = None

    # How far a Cartesian TARGET may lead the MEASURED TCP along the fingertips
    # (the measured TCP's z), in metres; None = no cap (the default). Under
    # impedance control that lead is the push, so this caps the push a model
    # may ask for: a longer lead is pulled back along the fingertips, sideways
    # and backwards stay as asked, the first cut of an episode logs a warning.
    # Deploy env YAMLs only, so recordings stay uncapped; RUN_SHEETS sheet 31
    # converts a force into a lead (ROADMAP F3). Cartesian control only.
    max_push_lead_m: float | None = None

    max_episode_steps: int | None = None  # FIXME: This is not used. Remove?

    # === Controller flexibility ===
    # Map control mode ("cartesian" / "joint") to the ros2_control controller
    # name to switch to. Unset entries fall back to the robot_config's
    # controller-name fields (crisp_py RobotConfig), then to legacy defaults.
    controller_names: dict = field(default_factory=dict)
    # Controllers that must be loaded in the controller manager before the env
    # reports ready. None (default) = only the controller for this env's own
    # control mode. Set explicitly for setups needing more (e.g. a trajectory
    # controller for homing).
    required_controllers: List[str] | None = None

    # === Named home poses (per-robot) ===
    # Joint configurations for THIS robot, keyed by pose name (e.g.
    # "close_to_table", "open_pose"). The recording scripts look here FIRST;
    # if a name is absent they fall back to the legacy Franka HomeConfig enum
    # (only when its joint count matches) and finally to the robot_config's
    # own home_config. Lengths must equal the robot's joint count.
    named_home_configs: dict = field(default_factory=dict)

    # Observation configuration (camera and sensor observations are always included if configured)
    observations_to_include_to_state: List[str] = field(
        default_factory=lambda: [
            ObservationKeys.CARTESIAN_OBS,
            ObservationKeys.JOINT_OBS,
            ObservationKeys.GRIPPER_OBS,
            ObservationKeys.TARGET_OBS,
        ]
    )

    def __post_init__(self):
        """Post-initialization checks."""
        if (
            self.robot_config.has_effort_feedback
            and ObservationKeys.EFFORT_OBS not in self.observations_to_include_to_state
        ):
            self.observations_to_include_to_state = list(self.observations_to_include_to_state) + [
                ObservationKeys.EFFORT_OBS
            ]

        if self.gripper_enabled is not None:
            logging.warning(
                "Deprecated: 'gripper_enabled' is deprecated, use 'gripper_mode' instead to set the control mode."
            )
        if self.gripper_continuous_control is not None:
            logging.warning(
                "Deprecated: 'gripper_continuous_control' is deprecated, use 'gripper_mode' instead to set the control mode."
            )

        if isinstance(self.gripper_mode, str):
            self.gripper_mode = GripperMode(self.gripper_mode)

        if isinstance(self.home_gripper, str):
            self.home_gripper = HomeGripper(self.home_gripper)

        if isinstance(self.cartesian_control_param_config, str):
            self.cartesian_control_param_config = find_config(
                self.cartesian_control_param_config
            ) or Path(self.cartesian_control_param_config)

        if isinstance(self.joint_control_param_config, str):
            self.joint_control_param_config = find_config(self.joint_control_param_config) or Path(
                self.joint_control_param_config
            )

        if (
            self.cartesian_control_param_config is not None
            and not self.cartesian_control_param_config.exists()
        ):
            raise FileNotFoundError(
                f"Cartesian control param config file not found: {self.cartesian_control_param_config}"
            )

        if (
            self.joint_control_param_config is not None
            and not self.joint_control_param_config.exists()
        ):
            raise FileNotFoundError(
                f"Joint control param config file not found: {self.joint_control_param_config}"
            )

        # Validate that the orientation representation is supported
        if isinstance(self.orientation_representation, str):
            self.orientation_representation = OrientationRepresentation(
                self.orientation_representation
            )

        supported_representations = [
            OrientationRepresentation.EULER,
            OrientationRepresentation.QUATERNION,
            OrientationRepresentation.ANGLE_AXIS,
            OrientationRepresentation.ROTATION_6D,
        ]
        if self.orientation_representation not in supported_representations:
            raise ValueError(
                f"Unsupported orientation representation: {self.orientation_representation}. "
                f"Supported: {supported_representations}"
            )

        self.safety_box = workspace_box(
            self.min_x, self.min_y, self.min_z, self.max_x, self.max_y, self.max_z
        )

    def get_metadata(self) -> dict:
        """Get metadata about the environment configuration.

        Returns:
            dict: Metadata dictionary containing control frequency, robot type, gripper type, and camera names.
        """
        return {
            "robot_config": self.robot_config.__dict__,
            "gripper_config": self.gripper_config.__dict__ if self.gripper_config else "None",
            "camera_config": [camera.__dict__ for camera in self.camera_configs],
            "sensor_config": [sensor.__dict__ for sensor in self.sensor_configs],
            "gripper_mode": str(self.gripper_mode),
            "gripper_threshold": self.gripper_threshold,
            "cartesian_control_param_config": str(self.cartesian_control_param_config),
            "joint_control_param_config": str(self.joint_control_param_config),
            "orientation_representation": getattr(
                self.orientation_representation, "value", str(self.orientation_representation)
            ),
            "use_relative_actions": self.use_relative_actions,
            "max_joint_speed": self.max_joint_speed,
            "max_startup_joint_offset": self.max_startup_joint_offset,
            "workspace_box": {k: v.tolist() for k, v in self.safety_box.items()},
            "max_target_step_m": self.max_target_step_m,
            "max_target_step_deg": self.max_target_step_deg,
            "max_push_lead_m": self.max_push_lead_m,
        }

    @classmethod
    def from_yaml(cls, yaml_path: Path, **overrides) -> "ManipulatorEnvConfig":  # noqa: ANN003
        """Load config from YAML file with optional overrides.

        Args:
            yaml_path: Path to the YAML configuration file
            **overrides: Additional parameters to override YAML values

        Returns:
            ManipulatorEnvConfig: Configured environment instance
        """
        with open(yaml_path, "r") as f:
            original_data = yaml.safe_load(f) or {}

        original_data.update(overrides)

        data = dict(original_data)  # Make a shallow copy to modify

        if "robot_config" in data:
            if not isinstance(data["robot_config"], dict):
                raise ValueError("robot_config must be a dictionary in the YAML file.")

            if "from_yaml" in data["robot_config"]:
                robot_yaml_path = find_config(data["robot_config"]["from_yaml"])
                if robot_yaml_path is None:
                    raise FileNotFoundError(
                        f"Robot config file '{data['robot_config']['from_yaml']}' not found in any CRISP config paths"
                    )
                data["robot_config"] = RobotConfig.from_yaml(yaml_path=robot_yaml_path.resolve())
            else:
                data["robot_config"] = make_robot_config(**data["robot_config"])

        if "gripper_config" in data and data["gripper_config"] is not None:
            gripper_cfg = data["gripper_config"]
            if not isinstance(gripper_cfg, dict):
                raise ValueError("gripper_config must be a dictionary in the YAML file.")
            if "from_yaml" in gripper_cfg:
                gripper_yaml_path = find_config(gripper_cfg["from_yaml"])
                if gripper_yaml_path is None:
                    raise FileNotFoundError(
                        f"Gripper config file '{gripper_cfg['from_yaml']}' not found in any CRISP config paths"
                    )
                data["gripper_config"] = GripperConfig.from_yaml(path=gripper_yaml_path.resolve())
            else:
                data["gripper_config"] = GripperConfig(**gripper_cfg)

        if "camera_configs" in data and isinstance(data["camera_configs"], list):
            data["camera_configs"] = []  # Reset to fill in properly
            for camera_cfg in original_data["camera_configs"]:
                if "from_yaml" in camera_cfg:
                    camera_yaml_path = find_config(camera_cfg["from_yaml"])
                    if camera_yaml_path is None:
                        raise FileNotFoundError(
                            f"Camera config file '{camera_cfg['from_yaml']}' not found in any CRISP config paths"
                        )
                    cam_config = CameraConfig.from_yaml(yaml_path=camera_yaml_path.resolve())
                    data["camera_configs"].append(cam_config)
                else:
                    data["camera_configs"].append(
                        CameraConfig(**camera_cfg) if isinstance(camera_cfg, dict) else camera_cfg
                    )

        if "sensor_configs" in data and isinstance(data["sensor_configs"], list):
            data["sensor_configs"] = []
            for sensor_config in original_data["sensor_configs"]:
                if "from_yaml" in sensor_config:
                    sensor_yaml_path = find_config(sensor_config["from_yaml"])
                    if sensor_yaml_path is None:
                        raise FileNotFoundError(
                            f"Sensor config file '{sensor_config['from_yaml']}' not found in any CRISP config paths"
                        )
                    sensor_cfg = SensorConfig.from_yaml(yaml_path=sensor_yaml_path.resolve())
                    data["sensor_configs"].append(sensor_cfg)
                else:
                    data["sensor_configs"].append(
                        SensorConfig(**sensor_config)
                        if isinstance(sensor_config, dict)
                        else sensor_config
                    )

        return cls(**data)


# === Franka Robotics FR3 Environment Configurations ===
@dataclass(kw_only=True)
class FrankaEnvConfig(ManipulatorEnvConfig, ABC):
    """Franka Gym Environment Configuration."""

    control_frequency: float = 30.0

    robot_config: RobotConfig = field(default_factory=lambda: FrankaConfig())

    # Default controller configurations for Franka
    cartesian_control_param_config: Path | None = field(
        default_factory=lambda: find_config("control/default_cartesian_impedance.yaml")
        or CRISP_CONFIG_PATH / "control" / "default_cartesian_impedance.yaml"
    )
    joint_control_param_config: Path | None = field(
        default_factory=lambda: find_config("control/fr3_joint_control.yaml")
        or CRISP_CONFIG_PATH / "control" / "fr3_joint_control.yaml"
    )


@dataclass
class NoCamFrankaEnvConfig(FrankaEnvConfig):
    """Franka Gym Environment Configuration."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig(min_value=0, max_value=1)
    )

    camera_configs: List[CameraConfig] = field(default_factory=lambda: [])


@dataclass
class LeftNoCamFrankaEnvConfig(NoCamFrankaEnvConfig):
    """Franka Gym Environment Configuration for the left robot without cameras."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig.from_yaml(
            path=(
                find_config("gripper_left.yaml") or CRISP_CONFIG_PATH / "gripper_left.yaml"
            ).resolve()
        )
    )


@dataclass
class RightNoCamFrankaEnvConfig(NoCamFrankaEnvConfig):
    """Franka Gym Environment Configuration for the right robot without cameras."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig.from_yaml(
            path=(
                find_config("gripper_right.yaml") or CRISP_CONFIG_PATH / "gripper_right.yaml"
            ).resolve()
        )
    )


@dataclass
class OnlyWristCamFrankaEnvConfig(FrankaEnvConfig):
    """Franka Gym Environment Configuration."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig(
            min_value=0,
            max_value=1,
            command_topic="gripper/gripper_position_controller/commands",
            joint_state_topic="gripper/joint_states",
            reboot_service="gripper/reboot_gripper",
            enable_torque_service="gripper/dynamixel_hardware_interface/set_dxl_torque",
        )
    )

    camera_configs: List[CameraConfig] = field(
        default_factory=lambda: [
            CameraConfig(
                camera_name="camera",
                camera_frame="wrist_link",
                resolution=[256, 256],
                camera_color_image_topic="camera/wrist_camera/color/image_rect_raw",
                camera_color_info_topic="camera/wrist_camera/color/camera_info",
            ),
        ]
    )


@dataclass
class RobotiqFrankaEnvConfig(FrankaEnvConfig):
    """Franka Gym Environment Configuration."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig(
            min_value=0,
            max_value=0.7,
            command_topic="robotiq_2f85/robotiq_gripper_controller/gripper_cmd",
            joint_state_topic="robotiq_2f85/joint_states",
            reboot_service="robotiq_2f85/reboot_gripper",
            enable_torque_service="robotiq_2f85/dynamixel_hardware_interface/set_dxl_torque",
        )
    )
    #   min_value: 0.8
    #   max_value: 0.0
    #   command_topic: "/robotiq_2f85/robotiq_gripper_controller/gripper_cmd"
    #   use_gripper_command_action: True
    #   max_delta: 1.0
    #   max_effort: 5.0

    camera_configs: List[CameraConfig] = field(
        default_factory=lambda: [
            CameraConfig(
                camera_name="camera",
                camera_frame="wrist_link",
                resolution=[256, 256],
                camera_color_image_topic="camera/wrist_camera/color/image_rect_raw",
                camera_color_info_topic="camera/wrist_camera/color/camera_info",
            ),
        ]
    )


@dataclass
class AlohaFrankaEnvConfig(FrankaEnvConfig):
    """Custom Franka Gym Environment Configuration for Franka with an Aloha gripper and cameras."""

    # The aloha gripper can be controlled in a continuous manner, so we set this to True.
    # For more information on the gripper, check: https://github.com/TUM-LSY/aloha4franka

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig.from_yaml(
            path=(
                find_config("gripper_aloha.yaml") or CRISP_CONFIG_PATH / "gripper_aloha.yaml"
            ).resolve()
        )
    )
    camera_configs: List[CameraConfig] = field(default_factory=lambda: [])

    max_episode_steps: int | None = 1000


@dataclass
class LeftAlohaFrankaEnvConfig(AlohaFrankaEnvConfig):
    """Custom Franka Gym Environment Configuration for the left robot with an Aloha gripper and cameras."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig.from_yaml(
            path=(
                find_config("gripper_left.yaml") or CRISP_CONFIG_PATH / "gripper_left.yaml"
            ).resolve()
        )
    )

    camera_configs: List[CameraConfig] = field(
        default_factory=lambda: [
            CameraConfig(
                camera_name="primary",
                camera_frame="primary_link",
                resolution=[256, 256],
                camera_color_image_topic="left_third_person_camera/color/image_raw",
                camera_color_info_topic="left_third_person_camera/color/camera_info",
            ),
            CameraConfig(
                camera_name="wrist",
                camera_frame="wrist_link",
                resolution=[256, 256],
                camera_color_image_topic="left_wrist_camera/color/image_rect_raw",
                camera_color_info_topic="left_wrist_camera/color/camera_info",
            ),
        ]
    )


@dataclass
class RightAlohaFrankaEnvConfig(AlohaFrankaEnvConfig):
    """Custom Franka Gym Environment Configuration for the right robot with an Aloha gripper and cameras."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig.from_yaml(
            path=(
                find_config("gripper_right.yaml") or CRISP_CONFIG_PATH / "gripper_right.yaml"
            ).resolve()
        )
    )

    camera_configs: List[CameraConfig] = field(
        default_factory=lambda: [
            CameraConfig(
                camera_name="primary",
                camera_frame="primary_link",
                resolution=[256, 256],
                camera_color_image_topic="right_third_person_camera/color/image_raw",
                camera_color_info_topic="right_third_person_camera/color/camera_info",
            ),
            CameraConfig(
                camera_name="wrist",
                camera_frame="wrist_link",
                resolution=[256, 256],
                camera_color_image_topic="right_wrist_camera/color/image_rect_raw",
                camera_color_info_topic="right_wrist_camera/color/camera_info",
            ),
        ]
    )


@dataclass
class NoCamNoGripperFrankaEnvConfig(FrankaEnvConfig):
    """Franka Gym Environment Configuration without cameras and gripper."""

    gripper_config: GripperConfig | None = field(
        default_factory=lambda: GripperConfig(min_value=0, max_value=1)
    )
    camera_configs: List[CameraConfig] = field(default_factory=lambda: [])

    gripper_mode: GripperMode | str = GripperMode.NONE


@dataclass(kw_only=True)
class UREnvConfig(ManipulatorEnvConfig):
    """Universal Robots (UR) Gym Environment Configuration."""

    control_frequency: float = 50.0

    robot_config: RobotConfig = field(default_factory=lambda: URConfig())
    gripper_config: GripperConfig | None = None
    camera_configs: List[CameraConfig] = field(default_factory=lambda: [])

    gripper_mode: GripperMode | str = GripperMode.NONE

    cartesian_control_param_config: Path | None = field(
        default_factory=lambda: find_config("control/ur_cartesian_impedance.yaml")
        or CRISP_CONFIG_PATH / "control" / "ur_cartesian_impedance.yaml"
    )
    joint_control_param_config: Path | None = field(
        default_factory=lambda: find_config("control/ur_joint_control.yaml")
        or CRISP_CONFIG_PATH / "control" / "ur_joint_control.yaml"
    )


def make_env_config(
    env_type: str,
    config_path: Path | str | None = None,
    **overrides,  # noqa: ANN003
) -> ManipulatorEnvConfig:
    """Factory function to create an environment configuration based on the type.

    This function allows for both predefined environment types and custom YAML configurations.
    It will first check if the type is in the predefined set, and if not, it will look for a YAML config file.

    Args:
        env_type: Type of environment configuration
        config_path: Optional path to YAML config file
        **overrides: Additional parameters to override defaults/YAML values

    Returns:
        ManipulatorEnvConfig: Configured environment instance
    """
    config_class = STRING_TO_CONFIG.get(env_type.lower())
    if config_class is None:
        config_path = find_config("envs/" + env_type.lower() + ".yaml")
        if config_path is None:
            raise ValueError(
                f"Unsupported environment type: {env_type}. The list of supported types are: {list_env_configs()}"
            )
        config_class = ManipulatorEnvConfig

    if config_path:
        config_path = Path(config_path) if isinstance(config_path, str) else config_path
        return config_class.from_yaml(config_path, **overrides)

    return config_class(**overrides)


def list_env_configs() -> list[str]:
    """List all available environment configurations."""
    predefined = list(STRING_TO_CONFIG.keys())
    other = list_configs_in_folder("envs")
    yaml_configs = [file.stem for file in other if file.suffix == ".yaml"]
    return predefined + yaml_configs


STRING_TO_CONFIG = {
    "right_aloha_franka": RightAlohaFrankaEnvConfig,
    "left_aloha_franka": LeftAlohaFrankaEnvConfig,
    "franka": FrankaEnvConfig,
    "robotiq_franka": RobotiqFrankaEnvConfig,
    "no_cam_franka": NoCamFrankaEnvConfig,
    "left_no_cam_franka": LeftNoCamFrankaEnvConfig,
    "right_no_cam_franka": RightNoCamFrankaEnvConfig,
    "only_wrist_cam_franka": OnlyWristCamFrankaEnvConfig,
    "no_cam_no_gripper_franka": NoCamNoGripperFrankaEnvConfig,
    "ur": UREnvConfig,
}
