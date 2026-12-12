import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG as ROBOT_CFG
from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.utils.fixstand_pose import load_fixstand_pose
from unitree_rl_lab.tasks.locomotion.terrains import VELOCITY_CURRICULUM_TERRAIN_CFG

G1_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
G1_STOP_THRESHOLD = 0.07
G1_FIXSTAND_POSE = load_fixstand_pose(ROBOT_CFG.joint_sdk_names)
G1_LEG_JOINTS = (".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint")


def qualified_foot_params(mode):
    """Use identical contact qualification for all three G1 foot rewards."""
    return {
        "mode": mode,
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FEET, preserve_order=True),
        "asset_cfg": SceneEntityCfg("robot", body_names=G1_FEET, preserve_order=True),
        "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
        "command_name": "base_velocity",
        "command_threshold": G1_STOP_THRESHOLD,
        "load_force": 30.0,
        "min_stance_time": 0.08,
        "min_swing_time": 0.10,
        "min_clearance": 0.04,
        "stand_sole_tolerance": 0.015,
    }


def push_robot_by_velocity_curriculum(env, env_ids):
    """Apply the velocity increment selected by the independent push curriculum."""
    push_limit = mdp.get_push_velocity_limit(env)
    if push_limit == 0.0:
        return
    mdp.push_by_setting_velocity(
        env, env_ids, velocity_range={"x": (-push_limit, push_limit), "y": (-push_limit, push_limit)}
    )


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=VELOCITY_CURRICULUM_TERRAIN_CFG.copy(),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=4, track_air_time=True)
    left_ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
        track_contact_points=True,
        max_contact_data_count_per_prim=16,
    )
    right_ground_contact = left_ground_contact.replace(prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link")
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # interval
    push_robot = EventTerm(
        func=push_robot_by_velocity_curriculum,
        mode="interval",
        interval_range_s=(5.0, 8.0),
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.EpisodeVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        segment_durations_s=(5.0, 5.0, 10.0),
        track_xy_in_yaw_frame=True,
        rel_standing_envs=0.20,
        rel_pure_turn_envs=0.15,
        pure_turn_yaw_range=(0.07, 0.2),
        standing_threshold=G1_STOP_THRESHOLD,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.1, 0.1), ang_vel_z=(-0.1, 0.1)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
        last_action = ObsTerm(func=mdp.last_action)
        # gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 0.8})
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )

        def __post_init__(self):
            self.history_length = 5

    # privileged observations
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_dynamic_std_exp,
        weight=3.0,
        params={
            "command_name": "base_velocity", "std": 0.5, "high_speed_std": 0.35,
            "progress_weight": 0.5, "command_threshold": G1_STOP_THRESHOLD,
        },
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.3,
        # Fix the yaw error scale independently of the command curriculum range.
        params={"command_name": "base_velocity", "std": 0.3, "res_scale": 1.0},
    )

    alive = RewTerm(func=mdp.is_alive, weight=2)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # -- base
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    yaw_rate_error = RewTerm(func=mdp.yaw_rate_error_l2, weight=-2.0, params={"command_name": "base_velocity"})
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_with_standing_target,
        weight=-0.2,
        params={
            "target_joint_positions": G1_FIXSTAND_POSE,
            "command_name": "base_velocity", "command_threshold": G1_STOP_THRESHOLD,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            )
        },
    )
    # Discourage fast arm swings while retaining arm motion for balance.
    joint_vel_arms = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_.*_joint",
                    ".*_elbow_joint",
                    ".*_wrist_.*",
                ],
            )
        },
    )
    joint_deviation_waists = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "waist.*",
                ],
            )
        },
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint", ".*_hip_yaw_joint"])},
    )

    # Full-body stop pose follows deployment FixStand; velocity costs target the legs.
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "target_joint_positions": G1_FIXSTAND_POSE,
            "command_name": "base_velocity", "command_threshold": G1_STOP_THRESHOLD,
        },
    )
    stand_joint_vel = RewTerm(
        func=mdp.stand_joint_vel_l2,
        weight=-0.05,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=G1_LEG_JOINTS),
            "command_name": "base_velocity", "command_threshold": G1_STOP_THRESHOLD,
        },
    )
    stand_feet_vel = RewTerm(
        func=mdp.stand_feet_vel_l2,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FEET, preserve_order=True),
            "command_name": "base_velocity", "command_threshold": G1_STOP_THRESHOLD,
            "linear_scale": 0.1, "angular_scale": 0.6,
        },
    )

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-10,
        params={"target_height": 0.78, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )

    # -- feet
    gait = RewTerm(
        func=mdp.QualifiedFootReward,
        weight=0.5,
        params={
            **qualified_foot_params("gait"),
            "gait_mode": "alternating",
        },
    )
    prolonged_support = RewTerm(
        func=mdp.QualifiedFootReward,
        weight=-1.0,
        params={**qualified_foot_params("prolonged_support"), "max_duration": 0.6},
    )
    feet_slide = RewTerm(
        func=mdp.ground_contact_slip,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FEET, preserve_order=True),
            "sensor_names": ("left_ground_contact", "right_ground_contact"),
            "force_threshold": 30.0,
        },
    )
    feet_flight = RewTerm(
        func=mdp.feet_flight_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FEET, preserve_order=True),
            "force_threshold": 1.0,
        },
    )
    feet_flat_support = RewTerm(
        func=mdp.loaded_foot_edge_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=G1_FEET, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=G1_FEET, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "load_force": 30.0,
            "clearance_tolerance": 0.015,
            "clearance_scale": 0.05,
        },
    )
    feet_clearance = RewTerm(
        func=mdp.QualifiedFootReward,
        weight=1.0,
        params={
            **qualified_foot_params("clearance"),
            "std": 0.05,
            # Target the lowest sole collision surface 15 cm above local ground.
            "target_height": 0.15,
            "max_swing_time": 0.45,
            "stand_max_foot_speed": 0.05,
            "stand_max_foot_ang_speed": 0.3,
            "stand_progress_weight": 0.5,
        },
    )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["(?!.*ankle.*).*"]),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_height = DoneTerm(
        func=mdp.root_clearance_below_minimum,
        params={"minimum_height": 0.2, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(
        func=mdp.terrain_levels_tracking,
        params={
            "tracking_error_ratio": 0.9,
            "yaw_error_floor": 0.45,
            "yaw_demotion_floor": 0.50,
            "fall_demotion_rate": 0.10,
            "fall_rate_window": 10,
        },
    )
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)
    ang_vel_cmd_levels = CurrTerm(mdp.ang_vel_cmd_levels)
    push_levels = CurrTerm(mdp.push_levels)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = max(self.scene.contact_forces.history_length, self.decimation)
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
