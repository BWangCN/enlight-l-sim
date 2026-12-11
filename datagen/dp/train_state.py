# Adapted from ManiSkill 3.0.1 (commit 62ff3a5), examples/baselines/diffusion_policy/train.py
# (https://github.com/haosulab/ManiSkill, Apache License 2.0), copied into datagen/
# (state-based Diffusion Policy on our datasets). The network (ConditionalUnet1D), the samplers and the demo loader
# are imported unmodified from that checkout ($DG/third_party/ManiSkill/examples/baselines/diffusion_policy).
# Changes, each marked "datagen:" below:
#   - our tasks (datagen.tasks), the environment of the demonstration file (env_info: task options such as the bowl
#     level, the label's control mode, the task's step limit);
#   - actions normalised to [-1, 1] per dimension from the training labels (datagen/dp/common.py): our pd_joint_pos
#     and pd_ee_pose take absolute, unnormalised targets while the agent predicts in [-1, 1]; the evaluation
#     environments map the prediction back;
#   - padding after the end of a demonstration repeats the last action (absolute control modes; upstream pads with a
#     zero arm delta, which fits only delta modes and is undefined otherwise);
#   - evaluation on seeded fresh episodes, each run for the task's step limit: validation seeds during training (for
#     the learning curve only, no checkpoint selection), and at the end the final EMA weights on the test seeds
#     (--num-test-episodes, 200), with Wilson 95% intervals; the same seeds for every run of a task;
#   - no wandb, no videos; outputs under $DG_RUNS/dp/<exp_name>, results also in $DG_LOGS/dp/.
ALGO_NAME = 'BC_Diffusion_state_UNet'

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
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.sampler import BatchSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# datagen: the upstream modules, imported from the pinned checkout (not copied, not modified)
sys.path.insert(0, os.path.join(os.environ["DG"], "third_party/ManiSkill/examples/baselines/diffusion_policy"))
from diffusion_policy.conditional_unet1d import ConditionalUnet1D  # noqa: E402
from diffusion_policy.utils import IterationBasedBatchSampler, load_demo_dataset, worker_init_fn  # noqa: E402

from datagen.dp.common import (LABELS, Normalizer, bowl_objects, evaluate_seeds, make_env_thunk,  # noqa: E402
                               summarize)


@dataclass
class Args:
    exp_name: str = "dp_state"
    """the name of this experiment (output folder $DG_RUNS/dp/<exp_name>)"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    demo_path: str = ""
    """datagen: a file written by datagen/dp/make_data.py (its .json gives the task, the labels and the control mode)"""
    num_demos: Optional[int] = None
    """number of trajectories to load from the demo dataset"""
    total_iters: int = 50_000
    """total timesteps of the experiment"""
    batch_size: int = 1024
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
    num_dataload_workers: int = 0
    """the number of workers to use for loading the training data in the torch dataloader"""


class SmallDemoDataset_DiffusionPolicy(Dataset):  # Load everything into GPU memory
    def __init__(self, data_path, device, num_traj, norm: Normalizer = None):
        trajectories = load_demo_dataset(data_path, num_traj=num_traj, concat=False)
        # trajectories['observations'] is a list of np.ndarray (L+1, obs_dim)
        # trajectories['actions'] is a list of np.ndarray (L, act_dim)
        # datagen: normalise the actions to [-1, 1] with the training labels' per-dimension range
        self.norm = norm if norm is not None else Normalizer.fit(trajectories['actions'])
        trajectories['actions'] = [self.norm.normalize(a) for a in trajectories['actions']]

        for k, v in trajectories.items():
            for i in range(len(v)):
                trajectories[k][i] = torch.Tensor(v[i]).to(device)

        # Pre-compute all possible (traj_idx, start, end) tuples, this is very specific to Diffusion Policy
        self.obs_horizon, self.pred_horizon = obs_horizon, pred_horizon = args.obs_horizon, args.pred_horizon
        self.slices = []
        num_traj = len(trajectories['actions'])
        total_transitions = 0
        for traj_idx in range(num_traj):
            L = trajectories['actions'][traj_idx].shape[0]
            assert trajectories['observations'][traj_idx].shape[0] == L + 1
            total_transitions += L

            # |o|o|                             observations: 2
            # | |a|a|a|a|a|a|a|a|               actions executed: 8
            # |p|p|p|p|p|p|p|p|p|p|p|p|p|p|p|p| actions predicted: 16
            pad_before = obs_horizon - 1
            # Pad before the trajectory, so the first action of an episode is in "actions executed"
            # obs_horizon - 1 is the number of "not used actions"
            pad_after = pred_horizon - obs_horizon
            # Pad after the trajectory, so all the observations are utilized in training
            # Note that in the original code, pad_after = act_horizon - 1, but I think this is not the best choice
            self.slices += [
                (traj_idx, start, start + pred_horizon) for start in range(-pad_before, L - pred_horizon + pad_after)
            ]  # slice indices follow convention [start, end)

        print(f"Total transitions: {total_transitions}, Total obs sequences: {len(self.slices)}")
        self.total_transitions = total_transitions
        self.trajectories = trajectories

    def __getitem__(self, index):
        traj_idx, start, end = self.slices[index]
        L, act_dim = self.trajectories['actions'][traj_idx].shape

        obs_seq = self.trajectories['observations'][traj_idx][max(0, start):start + self.obs_horizon]
        # start+self.obs_horizon is at least 1
        act_seq = self.trajectories['actions'][traj_idx][max(0, start):end]
        if start < 0:  # pad before the trajectory
            obs_seq = torch.cat([obs_seq[0].repeat(-start, 1), obs_seq], dim=0)
            act_seq = torch.cat([act_seq[0].repeat(-start, 1), act_seq], dim=0)
        if end > L:  # pad after the trajectory
            # datagen: absolute control modes: the robot stays still by repeating the last target (arm and gripper)
            act_seq = torch.cat([act_seq, act_seq[-1:].repeat(end - L, 1)], dim=0)
        assert obs_seq.shape[0] == self.obs_horizon and act_seq.shape[0] == self.pred_horizon
        return {
            'observations': obs_seq,
            'actions': act_seq,
        }

    def __len__(self):
        return len(self.slices)


class Agent(nn.Module):
    def __init__(self, env, args):
        super().__init__()
        self.obs_horizon = args.obs_horizon
        self.act_horizon = args.act_horizon
        self.pred_horizon = args.pred_horizon
        assert len(env.single_observation_space.shape) == 2  # (obs_horizon, obs_dim)
        assert len(env.single_action_space.shape) == 1  # (act_dim, )
        assert (env.single_action_space.high == 1).all() and (env.single_action_space.low == -1).all()
        # denoising results will be clipped to [-1,1], so the action should be in [-1,1] as well
        self.act_dim = env.single_action_space.shape[0]

        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.act_dim,  # act_horizon is not used (U-Net doesn't care)
            global_cond_dim=np.prod(env.single_observation_space.shape),  # obs_horizon * obs_dim
            diffusion_step_embed_dim=args.diffusion_step_embed_dim,
            down_dims=args.unet_dims,
            n_groups=args.n_groups,
        )
        self.num_diffusion_iters = 100
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',  # has big impact on performance, try not to change
            clip_sample=True,  # clip output to [-1,1] to improve stability
            prediction_type='epsilon'  # predict noise (instead of denoised action)
        )

    def compute_loss(self, obs_seq, action_seq):
        B = obs_seq.shape[0]

        # observation as FiLM conditioning
        obs_cond = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)

        # sample noise to add to actions
        noise = torch.randn((B, self.pred_horizon, self.act_dim), device=device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device
        ).long()

        # add noise to the clean images(actions) according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action_seq = self.noise_scheduler.add_noise(
            action_seq, noise, timesteps)

        # predict the noise residual
        noise_pred = self.noise_pred_net(
            noisy_action_seq, timesteps, global_cond=obs_cond)

        return F.mse_loss(noise_pred, noise)

    def get_action(self, obs_seq):
        # obs_seq: (B, obs_horizon, obs_dim)
        B = obs_seq.shape[0]
        with torch.no_grad():
            obs_cond = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)

            # initialize action from Guassian noise
            noisy_action_seq = torch.randn((B, self.pred_horizon, self.act_dim), device=obs_seq.device)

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

    # dataloader setup (datagen: before the environments, which need the action normaliser)
    dataset = SmallDemoDataset_DiffusionPolicy(args.demo_path, device, num_traj=args.num_demos)
    norm = dataset.norm
    if args.num_demos is None:
        args.num_demos = len(dataset.trajectories['actions'])

    # env setup (datagen: the demonstration file's task and options, the label's control mode, the task's
    # step limit, CPU backend as the generators)
    T = int(env_info["max_episode_steps"])
    env_kwargs = {k: v for k, v in env_info["env_kwargs"].items() if k != "control_mode"}
    env_kwargs.update(obs_mode="state", reward_mode="sparse", max_episode_steps=T)
    thunk = make_env_thunk(env_info["env_id"], env_kwargs, labels, norm, args.obs_horizon)
    envs = gym.vector.AsyncVectorEnv([thunk for _ in range(args.num_eval_envs)], context="forkserver")
    reset_options = dict(meta["episodes"][0]["reset_kwargs"].get("options") or {})
    objects_fn = bowl_objects if env_info["env_id"] == "EnlightPutInBowl-v1" else None

    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    sampler = RandomSampler(dataset, replacement=False)
    batch_sampler = BatchSampler(sampler, batch_size=args.batch_size, drop_last=True)
    batch_sampler = IterationBasedBatchSampler(batch_sampler, args.total_iters)
    train_dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_dataload_workers,
        worker_init_fn=lambda worker_id: worker_init_fn(worker_id, base_seed=args.seed),
    )

    # agent setup
    agent = Agent(envs, args).to(device)
    optimizer = optim.AdamW(params=agent.parameters(),
                            lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)

    # Cosine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name='cosine',
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=args.total_iters,
    )

    # Exponential Moving Average
    # accelerates training and improves stability
    # holds a copy of the model weights
    ema = EMAModel(parameters=agent.parameters(), power=0.75)
    ema_agent = Agent(envs, args).to(device)

    timings = defaultdict(float)
    curve = []
    info = {"args": vars(args), "demo_path": args.demo_path, "demo_meta": {k: v for k, v in meta.items() if k != "episodes"},
            "labels": labels, "control_mode": LABELS[labels]["control_mode"], "env_id": env_info["env_id"],
            "env_kwargs": env_kwargs, "reset_options": reset_options, "max_episode_steps": T,
            "normalizer": norm.to_dict(), "transitions": dataset.total_transitions, "git": git_info(),
            "n_params": sum(p.numel() for p in agent.parameters())}
    print(json.dumps({k: v for k, v in info.items() if k not in ("demo_meta", "normalizer")}), flush=True)

    # datagen: validation on seeded fresh episodes (learning curve only)
    def validate(iteration):
        last_tick = time.time()
        ema.copy_to(ema_agent.parameters())
        ema_agent.eval()
        rows = evaluate_seeds(ema_agent, envs, [args.val_seed0 + i for i in range(args.num_val_episodes)], T, device,
                              reset_options, objects_fn=objects_fn)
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
    for iteration, data_batch in enumerate(train_dataloader):
        timings["data_loading"] += time.time() - last_tick

        # forward and compute loss
        last_tick = time.time()
        total_loss = agent.compute_loss(
            obs_seq=data_batch["observations"],  # obs_batch_dict['state'] is (B, L, obs_dim)
            action_seq=data_batch["actions"],  # (B, L, act_dim)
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
    torch.save({'agent': agent.state_dict(), 'ema_agent': ema_agent.state_dict(), 'normalizer': norm.to_dict(),
                'args': vars(args), 'labels': labels}, run_dir / "final.pt")
    ema_agent.eval()
    t0 = time.time()
    rows = evaluate_seeds(ema_agent, envs, [args.test_seed0 + i for i in range(args.num_test_episodes)], T, device,
                          reset_options, objects_fn=objects_fn)
    test = summarize(rows)
    test["seeds"] = [args.test_seed0, args.test_seed0 + args.num_test_episodes - 1]
    test["wall_s"] = round(time.time() - t0, 1)
    info.update(train_s=round(train_s, 1), final_loss=float(total_loss.item()), val_curve=curve, test=test,
                timings={k: round(v, 1) for k, v in timings.items()}, test_rows=rows)
    (run_dir / "result.json").write_text(json.dumps(info, indent=1))
    logs = pathlib.Path(os.environ["DG_LOGS"]) / "dp"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{run_name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"exp_name": run_name, "test": {k: v for k, v in test.items() if k != "by_object"},
                      "val_curve": curve, "train_s": round(train_s, 1)}, indent=1), flush=True)

    envs.close()
    writer.close()
