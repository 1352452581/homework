"""Configure ordinary and staged stair terrains in the original G1 task."""
import math
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.stair_training import STAGES, staged_stair_mesh
from unitree_rl_lab.tasks.locomotion.terrains import VELOCITY_CURRICULUM_TERRAIN_CFG


@configclass
class StairPatchCfg(terrain_gen.SubTerrainBaseCfg):
    function = staged_stair_mesh
    column: int = 0


def configure_mixed_stair_course(cfg, feet):
    terrain = VELOCITY_CURRICULUM_TERRAIN_CFG.copy()
    terrain.size = (10.0, 8.0)
    terrain.num_rows = len(STAGES)
    terrain.num_cols = 28
    terrain.curriculum = True
    # 20 ordinary columns preserve the original 30/35/20/15 ratio internally.
    for name, count in (("flat", 6), ("slope", 7), ("inverted_slope", 4), ("waves", 3)):
        terrain.sub_terrains[name].proportion = count / 28
    for col in range(20, 28):
        terrain.sub_terrains[f"stair_{col}"] = StairPatchCfg(column=col, proportion=1/28)
    cfg.scene.terrain.terrain_generator = terrain
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.stair_terrain_columns = tuple(range(20, 28))
    cfg.stair_speed = 0.7
    cfg.stair_spawn_yaw_tolerance = math.pi / 4
    cfg.episode_length_s = 40.0
    cfg.commands.base_velocity.class_type = mdp.StairTrainingVelocityCommand
    cfg.commands.base_velocity.segment_durations_s = (5.0, 5.0, 10.0, 20.0)
    cfg.curriculum.terrain_levels.func = mdp.stair_levels_progression
    cfg.events.reset_base.func = mdp.reset_base_with_stair_spawn
    cfg.terminations.time_out = DoneTerm(func=mdp.mixed_terrain_time_out, time_out=True)
    cfg.terminations.stair_success = DoneTerm(
        func=mdp.StairTraversalSuccess, time_out=True,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
                "success_mode": "traversal", "platform_hold_time": 0.6,
                "min_platform_stance": 0.08, "settle_time": 2.0},
    )
    cfg.terminations.out_of_course = DoneTerm(func=mdp.stair_out_of_course)
    cfg.rewards.stair_success = RewTerm(func=mdp.stair_success_bonus, weight=5.0)
