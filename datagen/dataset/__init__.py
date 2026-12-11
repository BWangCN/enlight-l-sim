"""Per-episode datasets. The master of every episode is its generator's recording (simulator states at every
step plus the logged commands, datagen/generators/common.py); images and robot states are produced from it by exact
state replay (datagen/generators/replay.py, datagen/dataset/render_cache.py)."""
