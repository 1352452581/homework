"""Shared mixed terrain for velocity-tracking curricula."""

import isaaclab.terrains as terrain_gen

VELOCITY_CURRICULUM_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    seed=42,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=9,
    num_cols=21,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.30),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.35, slope_range=(0.0, 0.15), platform_width=1.4
        ),
        "inverted_slope": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.20, slope_range=(0.0, 0.15), platform_width=1.4
        ),
        "waves": terrain_gen.HfWaveTerrainCfg(proportion=0.15, amplitude_range=(0.0, 0.06), num_waves=3),
    },
)
