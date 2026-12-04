"""Load a saved baseline checkpoint and play one greedy episode (agent plays with a copy of itself).

Proves the saved files are usable before later steps (cross-play pairing) depend on them.

Run:  python eval/load_check.py results/checkpoints/<name>.msgpack
The matching <name>.yaml next to it supplies the settings (layout, activation).
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import yaml
from flax import serialization

import jaxmarl
from jaxmarl.environments.overcooked import overcooked_layouts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from baseline_ippo_ff_overcooked import ActorCritic  # noqa: E402


def main(ckpt_path: str, seed: int = 0):
    ckpt_path = Path(ckpt_path)
    config = yaml.safe_load(ckpt_path.with_suffix(".yaml").read_text())
    # baseline yaml stores ENV_KWARGS.layout, train/ppo.py stores LAYOUT
    layout = config["LAYOUT"] if "LAYOUT" in config else config["ENV_KWARGS"]["layout"]

    env = jaxmarl.make("overcooked", layout=overcooked_layouts[layout])
    network = ActorCritic(env.action_space(env.agents[0]).n, activation=config["ACTIVATION"])

    # from_bytes needs a "template" pytree with the right structure, so init a fresh network first
    obs_dim = jnp.zeros(env.observation_space(env.agents[0]).shape).flatten()
    template = network.init(jax.random.PRNGKey(0), obs_dim)
    params = serialization.from_bytes(template, ckpt_path.read_bytes())

    @jax.jit
    def greedy_actions(obs):
        # same shared network for both agents; argmax instead of sampling
        return {a: jnp.argmax(network.apply(params, obs[a].flatten())[0].logits) for a in env.agents}

    step = jax.jit(env.step)
    key = jax.random.PRNGKey(seed)
    key, key_reset = jax.random.split(key)
    obs, state = env.reset(key_reset)
    total, done = 0.0, False
    while not done:
        key, key_step = jax.random.split(key)
        obs, state, reward, dones, _ = step(key_step, state, greedy_actions(obs))
        total += float(reward["agent_0"])
        done = bool(dones["__all__"])

    print(f"{ckpt_path.name}: layout={layout}, greedy self-play score = {total} ({int(total // 20)} soups)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
