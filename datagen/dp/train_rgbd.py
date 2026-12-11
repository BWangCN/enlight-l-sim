# Adapted from ManiSkill 3.0.1 (commit 62ff3a5), examples/baselines/diffusion_policy/train_rgbd.py
# (https://github.com/haosulab/ManiSkill, Apache License 2.0), copied into datagen/
# (image-based Diffusion Policy with both cameras on our datasets). The networks (ConditionalUnet1D, PlainConv)
# are imported unmodified from that checkout ($DG/third_party/ManiSkill/examples/baselines/diffusion_policy).
# Changes, each marked "datagen:" below:
#   - data: the labels of a datagen/dp/make_data.py file (the same labels, normaliser and episodes as the
#     state-based runs) with the images and robot states of the render cache;
#     observation = both cameras, IMAGE_SIZE downsampled 2x2 to 160x90 and stacked along the channels (upstream
#     stacks its cameras the same way), plus the dataset's robot state without the quaternion (24 values, no
#     privileged object state): datagen/dp/rgb.py;
#   - the evaluation environments render both cameras and compute the same observation with the same functions
#     (datagen/dp/rgb.py EnlightRGBObs, checked against the render cache by datagen/tests/test_dp_rgbd.py);
#   - actions normalised to [-1, 1] and padded after the end with the last action (absolute control modes), as
#     datagen/dp/train_state.py;
#   - batches gathered by index arithmetic on the GPU (datagen/dp/rgb.py Batcher: the same slices, padding and
#     sampling without replacement per epoch as upstream's Dataset + RandomSampler + IterationBasedBatchSampler);
#   - evaluation on seeded fresh episodes as train_state.py (validation seeds for the learning curve only, the
#     final EMA weights on the test seeds, Wilson 95% intervals); no wandb, no videos, no best-checkpoint
#     selection; outputs under $DG_RUNS/dp/<exp_name>, results also in $DG_LOGS/dp/;
#   - default budget 30,000 iterations at batch size 256: upstream's RGB settings for PickCube-v1 and
#     PushCube-v1 (baselines.sh).
ALGO_NAME = "BC_Diffusion_rgb_UNet"

import functools
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from diffusers.optimization import get_scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# datagen: the upstream modules, imported from the pinned checkout (not copied, not modified)
sys.path.insert(0, os.path.join(os.environ["DG"], "third_party/ManiSkill/examples/baselines/diffusion_policy"))
from diffusion_policy.conditional_unet1d import ConditionalUnet1D  # noqa: E402
from diffusion_policy.plain_conv import PlainConv  # noqa: E402

from datagen.dp.common import (LABELS, Normalizer, bowl_objects, evaluate_seeds, make_env_thunk,  # noqa: E402
                               summarize)
from datagen.dp.rgb import CAMERAS, STATE_DIM, STATE_KEYS, Batcher, EnlightRGBObs, load_rgb_demos  # noqa: E402


@dataclass
class Args:
    exp_name: str = "dp_rgb"
    """the name of this experiment (output folder $DG_RUNS/dp/<exp_name>)"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    demo_path: str = ""
    """datagen: a file written by datagen/dp/make_data.py; images and robot states come from the render cache of its set"""
    num_demos: Optional[int] = None
    """number of trajectories to load from the demo dataset"""
    total_iters: int = 30_000
    """total timesteps of the experiment (datagen: upstream's RGB setting for PickCube-v1 / PushCube-v1)"""
    batch_size: int = 256
    """the batch size of sample from the replay memory"""

    # Diffusion Policy specific arguments
    lr: float = 1e-4
    """the learning rate of the diffusion policy"""
    obs_horizon: int = 2  # Seems not very important in ManiSkill, 1, 2, 4 work well
    act_horizon: int = 8  # Seems not very important in ManiSkill, 4, 8, 15 work well
    pred_horizon: int = 16  # 16->8 leads to worse performance, maybe it is like generate a half image; 16->32, improvement is very marginal
    diffusion_step_embed_dim: int = 64  # not very important
    unet_dims: List[int] = field(default_factory=lambda: [64, 128, 256])  # default setting is about ~4.5M params
    n_groups: int = 8  # jigu says it is better to let each group have at least 8 channels; it seems 4 and 8 are simila
    image_downsample: int = 2
    """datagen: IMAGE_SIZE (320x180) divided by this factor (area mean)"""

    log_freq: int = 1000
    """the frequency of logging the training metrics"""
    eval_freq: int = 10_000
    """datagen: validation every eval_freq iterations (learning curve only)"""
    num_val_episodes: int = 50
    """datagen: validation episodes (seeds val_seed0 + [0, n))"""
    val_seed0: int = 21_000_000
    num_test_episodes: int = 200
    """datagen: final test episodes with the final EMA weights (seeds test_seed0 + [0, n))"""
    test_seed0: int = 20_000_000
    num_eval_envs: int = 10
    """the number of parallel environments to evaluate the agent on"""


class Agent(nn.Module):
    def __init__(self, act_dim: int, obs_state_dim: int, total_visual_channels: int, args: Args):
        super().__init__()
        self.obs_horizon = args.obs_horizon
        self.act_horizon = args.act_horizon
        self.pred_horizon = args.pred_horizon
        # datagen: dimensions passed explicitly (upstream reads them from the evaluation envs' spaces); rgb only
        self.act_dim = act_dim
        visual_feature_dim = 256
        self.visual_encoder = PlainConv(
            in_channels=total_visual_channels, out_dim=visual_feature_dim, pool_feature_map=True
        )
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.act_dim,  # act_horizon is not used (U-Net doesn't care)
            global_cond_dim=self.obs_horizon * (visual_feature_dim + obs_state_dim),
            diffusion_step_embed_dim=args.diffusion_step_embed_dim,
            down_dims=args.unet_dims,
            n_groups=args.n_groups,
        )
        self.num_diffusion_iters = 100
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",  # has big impact on performance, try not to change
            clip_sample=True,  # clip output to [-1,1] to improve stability
            prediction_type="epsilon",  # predict noise (instead of denoised action)
        )

    def encode_obs(self, obs_seq, eval_mode):
        rgb = obs_seq["rgb"].float() / 255.0  # (B, obs_horizon, 3*k, H, W)
        img_seq = rgb
        batch_size = img_seq.shape[0]
        img_seq = img_seq.flatten(end_dim=1)  # (B*obs_horizon, C, H, W)
        if hasattr(self, "aug") and not eval_mode:
            img_seq = self.aug(img_seq)  # (B*obs_horizon, C, H, W)
        visual_feature = self.visual_encoder(img_seq)  # (B*obs_horizon, D)
        visual_feature = visual_feature.reshape(
            batch_size, self.obs_horizon, visual_feature.shape[1]
        )  # (B, obs_horizon, D)
        feature = torch.cat(
            (visual_feature, obs_seq["state"]), dim=-1
        )  # (B, obs_horizon, D+obs_state_dim)
        return feature.flatten(start_dim=1)  # (B, obs_horizon * (D+obs_state_dim))

    def compute_loss(self, obs_seq, action_seq):
        B = obs_seq["state"].shape[0]
        device = action_seq.device  # datagen: upstream uses a module-level device

        # observation as FiLM conditioning
        obs_cond = self.encode_obs(
            obs_seq, eval_mode=False
        )  # (B, obs_horizon * obs_dim)

        # sample noise to add to actions
        noise = torch.randn((B, self.pred_horizon, self.act_dim), device=device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()

        # add noise to the clean images(actions) according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action_seq = self.noise_scheduler.add_noise(action_seq, noise, timesteps)

        # predict the noise residual
        noise_pred = self.noise_pred_net(
            noisy_action_seq, timesteps, global_cond=obs_cond
        )

        return F.mse_loss(noise_pred, noise)

    def get_action(self, obs_seq):
        # obs_seq['state']: (B, obs_horizon, obs_state_dim)
        B = obs_seq["state"].shape[0]
        with torch.no_grad():
            obs_seq["rgb"] = obs_seq["rgb"].permute(0, 1, 4, 2, 3)

            obs_cond = self.encode_obs(
                obs_seq, eval_mode=True
            )  # (B, obs_horizon * obs_dim)

            # initialize action from Guassian noise
            noisy_action_seq = torch.randn(
                (B, self.pred_horizon, self.act_dim), device=obs_seq["state"].device
            )

            for k in self.noise_scheduler.timesteps:
                # predict noise
                noise_pred = self.noise_pred_net(
                    sample=noisy_action_seq,
                    timestep=k,
                    global_cond=obs_cond,
                )

                # inverse diffusion step (remove noise)
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample

        # only take act_horizon number of actions
        start = self.obs_horizon - 1
        end = start + self.act_horizon
        return noisy_action_seq[:, start:end]  # (B, act_horizon, act_dim)


def git_info() -> dict:
    root = pathlib.Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return {"commit": head, "dirty": bool(dirty)}


if __name__ == "__main__":
    import gymnasium as gym

    args = tyro.cli(Args)
    run_name = args.exp_name
    # datagen: outputs under $DG_RUNS/dp/<exp_name>
    run_dir = pathlib.Path(os.environ["DG_RUNS"]) / "dp" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(pathlib.Path(args.demo_path).with_suffix(".json").read_text())
    env_info = meta["env_info"]
    labels = meta["labels"]
    assert env_info["env_kwargs"]["control_mode"] == LABELS[labels]["control_mode"]
    assert args.obs_horizon + args.act_horizon - 1 <= args.pred_horizon
    assert args.obs_horizon >= 1 and args.act_horizon >= 1 and args.pred_horizon >= 1

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # datagen: data (labels from the demo file, images and robot states from the render cache), on the GPU
    t_load = time.time()
    data = load_rgb_demos(args.demo_path, meta, args.image_downsample, args.num_demos)
    norm = Normalizer.fit(data["actions"])
    actions = torch.as_tensor(np.concatenate([norm.normalize(a) for a in data["actions"]]), device=device)
    rgb = torch.as_tensor(data["rgb"], device=device)
    state = torch.as_tensor(data["state"], device=device)
    batcher = Batcher(data["lens"], args.obs_horizon, args.pred_horizon, device, args.seed)
    if args.num_demos is None:
        args.num_demos = len(data["lens"])
    load_s = time.time() - t_load
    print(f"Total transitions: {int(data['lens'].sum())}, Total obs sequences: {batcher.n}, frames {rgb.shape}, "
          f"{rgb.numel() / 1e9:.2f} GB of images, loaded in {load_s:.0f} s, checks {json.dumps(data['checks'])}",
          flush=True)
    del data

    # env setup (datagen: the demonstration file's task and options, the label's control mode, the task's
    # step limit, CPU backend as the generators, both cameras rendered)
    T = int(env_info["max_episode_steps"])
    env_kwargs = {k: v for k, v in env_info["env_kwargs"].items() if k != "control_mode"}
    env_kwargs.update(obs_mode="rgb", reward_mode="sparse", max_episode_steps=T)
    thunk = make_env_thunk(env_info["env_id"], env_kwargs, labels, norm, args.obs_horizon,
                           obs_wrappers=(functools.partial(EnlightRGBObs, factor=args.image_downsample),))
    envs = gym.vector.AsyncVectorEnv([thunk for _ in range(args.num_eval_envs)], context="forkserver")
    space = envs.single_observation_space
    assert tuple(space["rgb"].shape) == (args.obs_horizon,) + tuple(rgb.shape[2:]) + (rgb.shape[1],), space
    assert tuple(space["state"].shape) == (args.obs_horizon, STATE_DIM), space
    reset_options = dict(meta["episodes"][0]["reset_kwargs"].get("options") or {})
    objects_fn = bowl_objects if env_info["env_id"] == "EnlightPutInBowl-v1" else None

    def to_obs(obs):
        return {"rgb": torch.as_tensor(obs["rgb"], device=device),
                "state": torch.as_tensor(obs["state"], dtype=torch.float32, device=device)}

    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # agent setup
    agent = Agent(actions.shape[1], STATE_DIM, rgb.shape[1], args).to(device)
    optimizer = optim.AdamW(
        params=agent.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6
    )

    # Cosine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=args.total_iters,
    )

    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    ema = EMAModel(parameters=agent.parameters(), power=0.75)
    ema_agent = Agent(actions.shape[1], STATE_DIM, rgb.shape[1], args).to(device)

    timings = defaultdict(float)
    curve = []
    info = {"args": vars(args), "algo": ALGO_NAME, "demo_path": args.demo_path,
            "demo_meta": {k: v for k, v in meta.items() if k != "episodes"}, "labels": labels,
            "control_mode": LABELS[labels]["control_mode"], "env_id": env_info["env_id"], "env_kwargs": env_kwargs,
            "reset_options": reset_options, "max_episode_steps": T, "normalizer": norm.to_dict(),
            "transitions": int(batcher.act_off[-1].item() + batcher.lens[-1].item()), "git": git_info(),
            "observation": {"cameras": list(CAMERAS), "image_hw": list(rgb.shape[2:]),
                            "image_downsample": args.image_downsample, "state_keys": list(STATE_KEYS),
                            "state_dim": STATE_DIM},
            "data_load_s": round(load_s, 1), "n_params": sum(p.numel() for p in agent.parameters())}
    print(json.dumps({k: v for k, v in info.items() if k not in ("demo_meta", "normalizer")}), flush=True)

    # datagen: validation on seeded fresh episodes (learning curve only)
    def validate(iteration):
        last_tick = time.time()
        ema.copy_to(ema_agent.parameters())
        ema_agent.eval()
        rows = evaluate_seeds(ema_agent, envs, [args.val_seed0 + i for i in range(args.num_val_episodes)], T, device,
                              reset_options, to_obs=to_obs, objects_fn=objects_fn)
        ema_agent.train()
        s = summarize(rows)
        timings["eval"] += time.time() - last_tick
        writer.add_scalar("val/success_once", s["success_once"], iteration)
        writer.add_scalar("val/success_at_end", s["success_at_end"], iteration)
        curve.append({"iteration": iteration, "success_once": s["success_once"], "success_at_end": s["success_at_end"],
                      "wall_s": round(time.time() - last_tick, 1)})
        print(f"iteration {iteration}: val success_once {s['success_once']:.3f} at_end {s['success_at_end']:.3f}",
              flush=True)

    def log_metrics(iteration):
        if iteration % args.log_freq == 0:
            writer.add_scalar(
                "charts/learning_rate", optimizer.param_groups[0]["lr"], iteration
            )
            writer.add_scalar("losses/total_loss", total_loss.item(), iteration)
            for k, v in timings.items():
                writer.add_scalar(f"time/{k}", v, iteration)

    # ---------------------------------------------------------------------------- #
    # Training begins.
    # ---------------------------------------------------------------------------- #
    agent.train()
    t_start = time.time()
    pbar = tqdm(total=args.total_iters, mininterval=30)
    last_tick = time.time()
    for iteration, idx in enumerate(batcher.epochs(args.batch_size, args.total_iters)):
        oi, ai = batcher.indices(idx)  # datagen: index gather instead of the DataLoader
        timings["data_loading"] += time.time() - last_tick

        # forward and compute loss
        last_tick = time.time()
        total_loss = agent.compute_loss(
            obs_seq={"rgb": rgb[oi], "state": state[oi]},  # rgb (B, L, C, H, W) uint8, state (B, L, obs_dim)
            action_seq=actions[ai],  # (B, L, act_dim)
        )
        timings["forward"] += time.time() - last_tick

        # backward
        last_tick = time.time()
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        lr_scheduler.step()  # step lr scheduler every batch, this is different from standard pytorch behavior
        timings["backward"] += time.time() - last_tick

        # ema step
        last_tick = time.time()
        ema.step(agent.parameters())
        timings["ema"] += time.time() - last_tick

        # Evaluation (datagen: validation, not at iteration 0 and not at the end: the test follows)
        if iteration > 0 and iteration % args.eval_freq == 0:
            validate(iteration)
        log_metrics(iteration)
        pbar.update(1)
        pbar.set_postfix({"loss": total_loss.item()})
        last_tick = time.time()
    train_s = time.time() - t_start

    # datagen: final EMA weights, saved, then tested on the test seeds
    ema.copy_to(ema_agent.parameters())
    torch.save({"agent": agent.state_dict(), "ema_agent": ema_agent.state_dict(), "normalizer": norm.to_dict(),
                "args": vars(args), "labels": labels}, run_dir / "final.pt")
    ema_agent.eval()
    t0 = time.time()
    rows = evaluate_seeds(ema_agent, envs, [args.test_seed0 + i for i in range(args.num_test_episodes)], T, device,
                          reset_options, to_obs=to_obs, objects_fn=objects_fn)
    test = summarize(rows)
    test["seeds"] = [args.test_seed0, args.test_seed0 + args.num_test_episodes - 1]
    test["wall_s"] = round(time.time() - t0, 1)
    info.update(train_s=round(train_s, 1), final_loss=float(total_loss.item()), val_curve=curve, test=test,
                timings={k: round(v, 1) for k, v in timings.items()}, test_rows=rows,
                gpu_max_memory_allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if device.type == "cuda" else None)
    (run_dir / "result.json").write_text(json.dumps(info, indent=1))
    logs = pathlib.Path(os.environ["DG_LOGS"]) / "dp"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{run_name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"exp_name": run_name, "test": {k: v for k, v in test.items() if k != "by_object"},
                      "val_curve": curve, "train_s": round(train_s, 1)}, indent=1), flush=True)

    envs.close()
    writer.close()
