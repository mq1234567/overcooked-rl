# overcooked-rl

Training AI agents to cook together in Overcooked (2-player kitchen game), using [JaxMARL](https://github.com/FLAIROx/JaxMARL).

1. **Teamwork:** train agents that cook well together, then test how well they work with partners they never trained with (cross-play), and whether training against many partners (Fictitious Co-Play) closes the gap.
2. **Saboteur:** train a "bad teammate" that finds the weak spots in the trained agents.

## Repo layout

```
train/      training code: ppo.py = my own PPO (Step 2), baseline_ippo_ff_overcooked.py = vendored JaxMARL baseline
eval/       smoke test, checkpoint loading, later: pairing agents and scoring
configs/    settings for each run (hydra yaml)
results/    saved scores and plots; results/checkpoints/ holds trained agents (not in git)
notebooks/  Kaggle notebooks
```

## Local setup (CPU, for quick tests)

```bash
conda create -n overcooked-rl python=3.11 -y
conda activate overcooked-rl
pip install -r requirements.txt

python eval/smoke_test.py      # two random agents play one game
python train/baseline_ippo_ff_overcooked.py NUM_ENVS=8 TOTAL_TIMESTEPS=2e4 WANDB_MODE=disabled   # ~30 s
python eval/load_check.py results/checkpoints/<name>.msgpack
```

Any config key can be overridden on the command line as `KEY=VALUE` (hydra).

## GPU runs (Kaggle)

Open `notebooks/kaggle_baseline.ipynb` on Kaggle (File → Import Notebook → GitHub), set Accelerator = GPU T4, Internet = On, add the secret `WANDB_API_KEY`, then Save Version → Save & Run All. The notebook pulls this repo, installs the CUDA build of JAX, trains, and logs to the W&B project `overcooked-rl`.

## Saved agents

Each run writes, per seed, to `results/checkpoints/`:

- `ippo_ff_<layout>_seed<SEED>-<i>_lr<LR>_steps<TOTAL_TIMESTEPS>.msgpack`: network weights (`flax.serialization`)
- same name `.yaml`: full settings used, so the agent can be rebuilt without guessing
- same name `_returns.npy`: training curve (mean episode return per update)

`i` is the index within `NUM_SEEDS`: the script splits the `SEED` key into `NUM_SEEDS` independent training runs.

## Baseline: JaxMARL IPPO on Cramped Room

**What it does.** `train/baseline_ippo_ff_overcooked.py` is JaxMARL's ready-made PPO for Overcooked, copied unchanged except for config paths and checkpoint saving (changes are marked in the file). Both cooks are controlled by **one shared network** (two 64-unit MLPs: a policy head and a value head) that sees each agent's own view of the kitchen, so it is self-play: the agent only ever trains with a copy of itself. Reward is the team's sparse reward (+20 per soup delivered) plus a "shaped" helper reward (e.g. for putting onions in the pot) that is faded out linearly over the first 2.5M steps, so by the end the agents optimise the true score only. The whole loop (16 parallel games × 128 steps per update, 5M steps total) is compiled with `jax.jit`, which is why it is fast on a GPU.

**Config:** `configs/baseline_ippo_cramped_room.yaml` (LR 2.5e-4, 16 envs, 128 steps, 5M timesteps, seed 30).

**Result (1 seed, Kaggle T4):** final mean episode return = **240**, i.e. **12 soups per 400-step episode**. Training took **~2 minutes** (116 s) for 5M steps. The return passes 230 by ~1M steps and stays at 240 from ~2.5M steps on, after the shaped reward has fully faded out, so the agents learned the real task rather than only the helper reward. [W&B run](https://forge.coreweave.com/wandb/mqxia003-ucl/overcooked-rl/runs/im1ctscz)

Caveat: this is **self-play** (the agent cooks with a copy of itself). The interesting question for Step 3 is how much of that 240 survives with a partner it never trained with.

![baseline curve](results/baseline_curve.png)

## Credits

The baseline script and config are from [JaxMARL](https://github.com/FLAIROx/JaxMARL) (Apache-2.0), commit `3f4f3d3f`.
