#!/usr/bin/env python3
"""LIBERO success rate of a policy served by xpu-serve, through LeRobot's own evaluation loop.

LeRobot's lerobot-eval pieces do everything but the network: make_env (LiberoEnvConfig defaults: 360 x 360 cameras,
the task's fixed initial states, hard resets, relative control), the LIBERO env processor (images turned 180 degrees,
the 8-value state), eval_policy / rollout (seeds, step limits, success). The policy is XsPolicy below: it sends each
observation to xpu-serve's POST /v1/policy/act (raw images, raw state, the task) and plays the first n_action_steps of
the returned chunk, as LeRobot's PI05Policy.select_action does with --policy.n_action_steps=10. Normalization, resizing,
the prompt and the flow all happen in xpu-serve.

One line of JSON per episode goes to --out; tasks already there are skipped, so a run can be resumed.

    MUJOCO_GL=egl python libero_eval.py --servers http://127.0.0.1:8301 --policy-dir <checkpoint> \
        --suite libero_spatial --tasks 0-9 --episodes 50 --batch 5 --tag f16 --out f16.jsonl
"""

import argparse
import base64
import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import torch


def stable_seed(*parts):
    """A noise seed from the episode's identity, the same for every precision (paired comparisons)."""
    digest = hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:7], "little")


class Identity:
    """The policy pre/postprocessor slot: xpu-serve normalizes, tokenizes and unnormalizes itself."""

    steps = ()

    def __call__(self, x):
        return x

    def reset(self):
        pass


def make_policy_class():
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pretrained import PreTrainedPolicy

    class XsPolicy(XsClient, PreTrainedPolicy):
        """LeRobot's select_action contract over xpu-serve: a chunk per sub-env, its first n_action_steps played."""

        config_class = PreTrainedConfig
        name = "xpu_serve"

        def __init__(self, config, **kw):
            PreTrainedPolicy.__init__(self, config)
            self.setup(**kw)

        def get_optim_params(self):
            raise NotImplementedError

        def forward(self, batch):
            raise NotImplementedError

        def predict_action_chunk(self, batch, **_):
            raise NotImplementedError

    return XsPolicy


class XsClient:
    """The HTTP half of XsPolicy."""

    def setup(self, servers, n_action_steps, suite, task_id, cameras, timeout=120.0):
        self.servers = servers
        self.n_action_steps = n_action_steps
        self.suite, self.task_id = suite, task_id
        self.cameras = cameras
        self.timeout = timeout
        self.sessions = [requests.Session() for _ in servers]
        self.pool = ThreadPoolExecutor(max_workers=len(servers))
        self.rollout = -1
        self.queue = deque()
        self.chunk = 0
        self.calls = 0
        self.call_s = 0.0
        self.lock = threading.Lock()

    def reset(self):
        self.rollout += 1
        self.queue.clear()
        self.chunk = 0

    def _request(self, server_ix, b, batch_size, obs):
        cams = {}
        for cam in self.cameras:
            img = obs[cam][b]  # [3, H, W] float in [0, 1], already turned by the env processor
            hwc = (img.permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous().numpy()
            cams[cam] = {"width": int(hwc.shape[1]), "height": int(hwc.shape[0]),
                         "data": base64.b64encode(hwc.tobytes()).decode()}
        episode = self.rollout * batch_size + b
        body = {"cameras": cams, "state": obs["observation.state"][b].tolist(), "instruction": obs["task"][b],
                "seed": stable_seed(self.suite, self.task_id, episode, self.chunk)}
        t = time.time()
        r = self.sessions[server_ix].post(self.servers[server_ix] + "/v1/policy/act", json=body, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"{self.servers[server_ix]}: {r.status_code} {r.text[:500]}")
        with self.lock:
            self.calls += 1
            self.call_s += time.time() - t
        return np.asarray(r.json()["actions"], dtype=np.float32)[: self.n_action_steps]

    def select_action(self, obs, **_):
        if not self.queue:
            batch_size = obs["observation.state"].shape[0]
            n = len(self.servers)

            def server_job(s):  # one request at a time per server: a waiting call would be answered 409
                return [(b, self._request(s, b, batch_size, obs)) for b in range(s, batch_size, n)]

            chunks = [None] * batch_size
            for done in self.pool.map(server_job, range(n)):
                for b, actions in done:
                    chunks[b] = actions
            stacked = torch.from_numpy(np.stack(chunks))  # [B, n_action_steps, action_dim]
            self.queue.extend(stacked.transpose(0, 1))
            self.chunk += 1
        return self.queue.popleft()


def task_ids(text, count):
    if text == "all":
        return list(range(count))
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servers", required=True, help="comma-separated xpu-serve base URLs")
    ap.add_argument("--policy-dir", required=True, help="the checkpoint the server runs (its config.json)")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--tasks", default="all", help="task ids: all, or e.g. 0-4,7")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--batch", type=int, default=10, help="episodes run together (sub-envs)")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000, help="lerobot-eval's default seed")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert args.episodes % args.batch == 0, "episodes must be a multiple of batch (each sub-env owns init states)"

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.scripts.lerobot_eval import eval_policy

    XsPolicy = make_policy_class()
    servers = [s.rstrip("/") for s in args.servers.split(",")]
    info = requests.get(servers[0] + "/v1/policy/info", timeout=30).json()
    policy_cfg = PreTrainedConfig.from_pretrained(args.policy_dir)
    policy_cfg.n_action_steps = args.n_action_steps
    policy_cfg.device = "cpu"

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["suite"], r["task_id"], r["episode"]))

    from libero.libero import benchmark
    n_tasks = benchmark.get_benchmark_dict()[args.suite]().n_tasks
    for task_id in task_ids(args.tasks, n_tasks):
        if all((args.suite, task_id, e) in done for e in range(args.episodes)):
            print(f"{args.suite} task {task_id}: done already", flush=True)
            continue
        t0 = time.time()
        env_cfg = LiberoEnvConfig(task=args.suite, task_ids=[task_id])
        envs = make_env(env_cfg, n_envs=args.batch, use_async_envs=args.batch > 1)
        env = envs[args.suite][task_id]
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
        cameras = [c["name"] for c in info["cameras"] if "empty_camera" not in c["name"]]
        policy = XsPolicy(policy_cfg, servers=servers, n_action_steps=args.n_action_steps, suite=args.suite,
                          task_id=task_id, cameras=cameras)
        with torch.no_grad():
            result = eval_policy(env=env, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                                 preprocessor=Identity(), postprocessor=Identity(), n_episodes=args.episodes,
                                 max_episodes_rendered=0, videos_dir=None, return_episode_data=False,
                                 start_seed=args.seed)
        env.close()
        wall = time.time() - t0
        task = env_cfg.task
        with open(args.out, "a") as f:
            for ep in result["per_episode"]:
                f.write(json.dumps({"tag": args.tag, "suite": args.suite, "task_id": task_id,
                                    "episode": ep["episode_ix"], "init_state": ep["episode_ix"],
                                    "seed": ep["seed"], "success": bool(ep["success"]),
                                    "max_reward": ep["max_reward"]}) + "\n")
        agg = result["aggregated"]
        print(f"{args.suite} task {task_id}: {agg['n_success']}/{agg['n_episodes']} "
              f"({agg['pc_success']:.1f}%), {wall:.0f} s, {policy.calls} calls, "
              f"{1000 * policy.call_s / max(policy.calls, 1):.0f} ms a call", flush=True)


if __name__ == "__main__":
    main()
