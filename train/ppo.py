'''
My own PPO for 2-player Overcooked (outline Step 2).

Goal: match the baseline curve of train/baseline_ippo_ff_overcooked.py
(return ~240 on Cramped Room by ~1M env steps, same hyperparameters).

Like the baseline, both cooks share ONE network (self-play): every update we
treat each (game, agent) pair as one "actor", so with 16 games x 2 agents
there are 32 actors.

Quick CPU check (~2-3 min per seed): TOTAL_TIMESTEPS=1500000 "SEEDS=[1,2,3]".
Baseline numbers for exactly that setting (mean of 3 seeds, sparse return):
  env step   0.2M  0.4M  0.6M  0.8M  1.0M  1.2M  1.5M
  return       20    53    97   141   182   192   208   (seeds end in 201-212)
A correct PPO lands within roughly +-20 of this. Note LR decays to 0 at
TOTAL_TIMESTEPS, so a shorter run learns slower than the 5M GPU run.

Functions marked TODO(you) are mine to write. Everything else is plumbing.
Suggested order: shaped_reward_weight -> sample_actions -> calc_gae
                 -> ppo_loss -> split_into_minibatches

Run (tiny CPU test):
  python train/ppo.py configs/ppo_cramped_room.yaml TOTAL_TIMESTEPS=20000 WANDB_MODE=disabled

Shape names used in comments:
  NUM_ACTORS = 2 agents x NUM_ENVS   (32)
  OBS_DIM    = flattened observation  (5*4*26 = 520 on Cramped Room)
  N          = NUM_STEPS x NUM_ACTORS (all samples in one rollout, 4096)
'''

import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
import yaml
from flax import serialization
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

import jaxmarl
from jaxmarl.environments.overcooked import overcooked_layouts
from jaxmarl.wrappers.baselines import LogWrapper

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "results" / "checkpoints"


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    '''
    Two separate 2-layer MLPs (64 units each) on the same input:
    - actor:  obs -> logits over the 6 actions (as a Categorical distribution)
    - critic: obs -> value estimate V(obs)
    (flax needs a class here; this is the same network as the baseline)

    INPUT
    - x: shape (..., OBS_DIM)

    OUTPUT
    - pi: distrax.Categorical with batch shape (...)
    - value: shape (...)
    '''
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        act = nn.relu if self.activation == "relu" else nn.tanh

        logits = act(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        logits = act(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(logits))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(logits)

        value = act(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x))
        value = act(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(value))
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(value)

        return distrax.Categorical(logits=logits), value.squeeze(-1)


class Transition(NamedTuple):
    '''
    One rollout step for every actor. After collect_rollout each field has
    a leading time axis: shape (NUM_STEPS, NUM_ACTORS, ...)
    '''
    obs: jnp.ndarray       # (NUM_ACTORS, OBS_DIM)
    action: jnp.ndarray    # (NUM_ACTORS,)
    log_prob: jnp.ndarray  # (NUM_ACTORS,) log pi_old(action | obs)
    value: jnp.ndarray     # (NUM_ACTORS,) V_old(obs)
    reward: jnp.ndarray    # (NUM_ACTORS,) sparse + weighted shaped reward
    done: jnp.ndarray      # (NUM_ACTORS,) True if the episode ended at this step


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def load_config(path, overrides):
    '''
    Read a yaml config, then apply command-line overrides like "LR=0.001"
    '''
    config = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        config[key] = yaml.safe_load(value)  # "0.001" -> float, "true" -> bool, "[1,2]" -> list

    config["NUM_ACTORS"] = 2 * config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"]) // (config["NUM_STEPS"] * config["NUM_ENVS"])
    config["MINIBATCH_SIZE"] = config["NUM_STEPS"] * config["NUM_ACTORS"] // config["NUM_MINIBATCHES"]
    return config


def make_env(config):
    '''
    Overcooked wrapped in LogWrapper, which adds info["returned_episode_returns"]
    (the sparse return of the last finished episode) for logging
    '''
    env = jaxmarl.make("overcooked", layout=overcooked_layouts[config["LAYOUT"]])
    return LogWrapper(env, replace_info=False)


def init_train_state(config, env, key):
    '''
    Create the network, its random initial weights and the Adam optimizer,
    bundled in a flax TrainState (params + optimizer state + apply_fn)
    '''
    network = ActorCritic(env.action_space(env.agents[0]).n, activation=config["ACTIVATION"])
    obs_dim = int(np.prod(env.observation_space(env.agents[0]).shape))
    params = network.init(key, jnp.zeros(obs_dim))

    if config["ANNEAL_LR"]:
        # one optimizer step per minibatch, so this many steps in total
        total_grad_steps = config["NUM_UPDATES"] * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]
        lr = optax.linear_schedule(config["LR"], 0.0, total_grad_steps)
    else:
        lr = config["LR"]

    tx = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate=lr, eps=1e-5),
    )
    return TrainState.create(apply_fn=network.apply, params=params, tx=tx)


def obs_dict_to_batch(obs, agents):
    '''
    Stack the per-agent observations into one batch for the shared network.
    Row order: [agent_0 game_0..game_15, agent_1 game_0..game_15]

    INPUT
    - obs: dict agent -> shape (NUM_ENVS, 5, 4, 26)

    OUTPUT
    - shape (NUM_ACTORS, OBS_DIM)
    '''
    stacked = jnp.stack([obs[a] for a in agents])  # (2, NUM_ENVS, 5, 4, 26)
    return stacked.reshape(len(agents) * stacked.shape[1], -1)


def per_agent_to_batch(x, agents):
    '''
    Same row order as obs_dict_to_batch, for per-agent scalars (reward, done)

    INPUT
    - x: dict agent -> shape (NUM_ENVS,)

    OUTPUT
    - shape (NUM_ACTORS,)
    '''
    return jnp.concatenate([x[a] for a in agents])


def batch_to_action_dict(action, agents):
    '''
    Inverse of the stacking above: split actions back per agent for env.step

    INPUT
    - action: shape (NUM_ACTORS,)

    OUTPUT
    - dict agent -> shape (NUM_ENVS,)
    '''
    per_agent = action.reshape(len(agents), -1)
    return {a: per_agent[i] for i, a in enumerate(agents)}


# ---------------------------------------------------------------------------
# PPO pieces: TODO(you)
# ---------------------------------------------------------------------------

def shaped_reward_weight(env_step, config):
    '''
    TODO(you)
    Weight on the shaped (helper) reward: 1.0 at env_step=0, falling linearly
    to 0.0 at env_step=REW_SHAPING_HORIZON, and 0.0 after that.

    INPUT
    - env_step: scalar (jnp int), env steps done so far
    - config: dict

    OUTPUT
    - scalar weight in [0, 1]

    Hint: jnp.clip, not Python if/else (env_step is a traced JAX value inside jit)
    '''
    raise NotImplementedError


def sample_actions(train_state, obs_batch, key):
    '''
    TODO(you)
    Run the shared network on every actor's observation and sample one action each.

    INPUT
    - train_state: TrainState (use train_state.apply_fn(train_state.params, x))
    - obs_batch: shape (NUM_ACTORS, OBS_DIM)
    - key: PRNG key for sampling

    OUTPUT
    - action: shape (NUM_ACTORS,) ints in 0..5
    - log_prob: shape (NUM_ACTORS,) log pi(action | obs), needed later for the PPO ratio
    - value: shape (NUM_ACTORS,) V(obs), needed later for GAE

    Hint: the network returns (pi, value); pi is a distrax.Categorical,
    look at pi.sample(seed=...) and pi.log_prob(...)
    '''
    raise NotImplementedError


def calc_gae(rewards, values, dones, last_value, gamma, gae_lambda):
    '''
    TODO(you)
    Generalised Advantage Estimation, computed backwards in time.

    For t = T-1 down to 0 (T = NUM_STEPS):
      next_value = last_value if t == T-1 else values[t+1]
      delta_t = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
      A_t     = delta_t + gamma * gae_lambda * (1 - dones[t]) * A_{t+1}     (A_T = 0)
    The (1 - done) masks stop value and advantage leaking across an episode boundary.

    INPUT
    - rewards, values, dones: shape (NUM_STEPS, NUM_ACTORS)
    - last_value: shape (NUM_ACTORS,), V of the observation after the last step
    - gamma, gae_lambda: scalars

    OUTPUT
    - advantages: shape (NUM_STEPS, NUM_ACTORS)
    - targets: shape (NUM_STEPS, NUM_ACTORS), value targets = advantages + values

    Hint: a plain Python loop over reversed(range(T)) works inside jit
    (it gets unrolled), then jnp.stack the list. jax.lax.scan(..., reverse=True)
    is the faster-to-compile version if you want to try it later.
    '''
    raise NotImplementedError


def ppo_loss(params, apply_fn, minibatch, config):
    '''
    TODO(you)
    Clipped PPO loss for one minibatch. To match the baseline exactly:

      pi, value  = apply_fn(params, obs)
      ratio      = exp(log pi(action) - old log_prob)
      A          = advantages normalised within the minibatch: (A - mean) / (std + 1e-8)
      actor_loss = -mean( min(ratio * A, clip(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A) )

      value_clipped = old_value + clip(value - old_value, -CLIP_EPS, CLIP_EPS)
      value_loss    = 0.5 * mean( max((value - targets)^2, (value_clipped - targets)^2) )

      entropy    = mean(pi.entropy())
      total_loss = actor_loss + VF_COEF * value_loss - ENT_COEF * entropy

    INPUT
    - params: network weights (the thing we differentiate with respect to)
    - apply_fn: network forward function
    - minibatch: tuple (transitions, advantages, targets), leading dim MINIBATCH_SIZE
        transitions: Transition with .obs (MINIBATCH_SIZE, OBS_DIM), .action, .log_prob, .value
        advantages, targets: shape (MINIBATCH_SIZE,)
    - config: dict

    OUTPUT
    - total_loss: scalar
    - (value_loss, actor_loss, entropy): scalars, for logging
    '''
    raise NotImplementedError


def split_into_minibatches(batch, key, num_minibatches):
    '''
    TODO(you)
    Flatten the time and actor axes, shuffle all samples, and cut them into
    equal minibatches.

    INPUT
    - batch: tuple (transitions, advantages, targets); every array in it has
      leading dims (NUM_STEPS, NUM_ACTORS), e.g. transitions.obs is (NUM_STEPS, NUM_ACTORS, OBS_DIM)
    - key: PRNG key for the shuffle
    - num_minibatches: int

    OUTPUT
    - list of num_minibatches tuples with the same structure, every array with
      leading dim N // num_minibatches   (N = NUM_STEPS * NUM_ACTORS)

    Hint: batch is a "pytree" (nested tuples of arrays). jax.tree.map(f, batch)
    applies f to every array in it and keeps the structure, so you can write the
    reshape / shuffle / slice once. jax.random.permutation gives the shuffle order.
    '''
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Training loop (plumbing)
# ---------------------------------------------------------------------------

def collect_rollout(train_state, env_state, obs, key, env_step, config, env):
    '''
    Play NUM_STEPS steps in all NUM_ENVS games at once with the current policy.

    jax.lax.scan(f, carry, None, length=T) is a jit-friendly for-loop: it calls
    carry, output = f(carry, None) T times and stacks the outputs along a new axis 0.

    OUTPUT
    - rollout: Transition, every field shape (NUM_STEPS, NUM_ACTORS, ...)
    - env_state, obs: game state after the last step (next rollout continues from here)
    - episode_returns: shape (NUM_STEPS, NUM_ENVS, 2), for logging only
    '''
    reward_weight = shaped_reward_weight(env_step, config)

    def one_step(carry, unused):
        env_state, obs, key = carry
        key, key_action, key_env = jax.random.split(key, 3)

        # choose actions for all actors with the shared network
        obs_batch = obs_dict_to_batch(obs, env.agents)  # (NUM_ACTORS, OBS_DIM)
        action, log_prob, value = sample_actions(train_state, obs_batch, key_action)

        # step every game (vmap = run env.step on each game in parallel)
        env_keys = jax.random.split(key_env, config["NUM_ENVS"])
        actions = batch_to_action_dict(action, env.agents)
        next_obs, env_state, reward, done, info = jax.vmap(env.step)(env_keys, env_state, actions)

        # training reward = sparse reward (+20 per soup) + weighted shaped reward
        sparse = per_agent_to_batch(reward, env.agents)
        shaped = per_agent_to_batch(info["shaped_reward"], env.agents)
        transition = Transition(
            obs=obs_batch,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=sparse + reward_weight * shaped,
            done=per_agent_to_batch(done, env.agents),
        )
        return (env_state, next_obs, key), (transition, info["returned_episode_returns"])

    (env_state, obs, _), (rollout, episode_returns) = jax.lax.scan(
        one_step, (env_state, obs, key), None, length=config["NUM_STEPS"]
    )
    return rollout, env_state, obs, episode_returns


def update_minibatch(train_state, minibatch, config):
    '''
    One gradient step on one minibatch.
    jax.value_and_grad returns the loss AND d(loss)/d(params) in one pass;
    has_aux=True lets ppo_loss also return the extra logging numbers.
    '''
    grad_fn = jax.value_and_grad(ppo_loss, has_aux=True)
    (total_loss, (value_loss, actor_loss, entropy)), grads = grad_fn(
        train_state.params, train_state.apply_fn, minibatch, config
    )
    train_state = train_state.apply_gradients(grads=grads)
    losses = {"total_loss": total_loss, "value_loss": value_loss, "actor_loss": actor_loss, "entropy": entropy}
    return train_state, losses


def update_step(runner, config, env):
    '''
    One full PPO iteration: collect a rollout, compute advantages,
    then UPDATE_EPOCHS passes of minibatch gradient steps.
    This whole function gets jax.jit-compiled once and then reused.

    INPUT / OUTPUT
    - runner: tuple (train_state, env_state, obs, key, env_step), everything that
      carries over between iterations
    '''
    train_state, env_state, obs, key, env_step = runner
    key, key_rollout = jax.random.split(key)

    # 1. play
    rollout, env_state, obs, episode_returns = collect_rollout(
        train_state, env_state, obs, key_rollout, env_step, config, env
    )

    # 2. advantages (need V of the observation after the last step)
    _, last_value = train_state.apply_fn(train_state.params, obs_dict_to_batch(obs, env.agents))
    advantages, targets = calc_gae(
        rollout.reward, rollout.value, rollout.done, last_value, config["GAMMA"], config["GAE_LAMBDA"]
    )

    # 3. learn
    for epoch in range(config["UPDATE_EPOCHS"]):
        key, key_shuffle = jax.random.split(key)
        minibatches = split_into_minibatches((rollout, advantages, targets), key_shuffle, config["NUM_MINIBATCHES"])
        for minibatch in minibatches:
            train_state, losses = update_minibatch(train_state, minibatch, config)

    env_step = env_step + config["NUM_STEPS"] * config["NUM_ENVS"]
    metrics = {
        "env_step": env_step,
        "returned_episode_returns": episode_returns.mean(),
        "shaped_reward_weight": shaped_reward_weight(env_step, config),
        **losses,  # from the last minibatch
    }
    return (train_state, env_state, obs, key, env_step), metrics


def train(config, seed):
    '''
    Train one agent from scratch with the given seed.

    OUTPUT
    - train_state: final network weights + optimizer
    - returns: shape (NUM_UPDATES,), mean episode return after each update
    '''
    env = make_env(config)
    key = jax.random.PRNGKey(seed)
    key, key_init, key_reset = jax.random.split(key, 3)

    train_state = init_train_state(config, env, key_init)
    obs, env_state = jax.vmap(env.reset)(jax.random.split(key_reset, config["NUM_ENVS"]))

    # config and env are fixed, so bake them in; jit then only traces `runner`
    update_fn = jax.jit(partial(update_step, config=config, env=env))
    runner = (train_state, env_state, obs, key, jnp.array(0))

    returns = []
    for update in range(config["NUM_UPDATES"]):
        runner, metrics = update_fn(runner)  # first call compiles (slow), then fast
        metrics = {k: float(v) for k, v in metrics.items()}
        returns.append(metrics["returned_episode_returns"])
        wandb.log(metrics)

        if update % 100 == 0 or update == config["NUM_UPDATES"] - 1:
            print(f"seed={seed}, update={update}/{config['NUM_UPDATES']}, "
                  f"env_step={int(metrics['env_step'])}, return={metrics['returned_episode_returns']:.1f}")

    return runner[0], np.array(returns)


def save_checkpoint(train_state, returns, config, seed):
    '''
    Same file format as the baseline: <name>.msgpack (weights), <name>.yaml (settings),
    <name>_returns.npy (training curve)
    '''
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"ppo_{config['LAYOUT']}_seed{seed}_lr{config['LR']:g}_steps{int(config['TOTAL_TIMESTEPS'])}"

    (CHECKPOINT_DIR / f"{name}.msgpack").write_bytes(serialization.to_bytes(train_state.params))
    with open(CHECKPOINT_DIR / f"{name}.yaml", "w") as f:
        yaml.safe_dump({**config, "SEED": seed}, f, sort_keys=False)
    np.save(CHECKPOINT_DIR / f"{name}_returns.npy", returns)
    print(f"saved {CHECKPOINT_DIR / name}.*  final return: {returns[-1]:.1f}")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python train/ppo.py CONFIG.yaml [KEY=VALUE ...]")
    config = load_config(sys.argv[1], sys.argv[2:])

    for seed in config["SEEDS"]:
        wandb.init(
            project=config["PROJECT"],
            name=f"ppo_{config['LAYOUT']}_seed{seed}",
            config={**config, "SEED": seed},
            mode=config["WANDB_MODE"],
        )
        train_state, returns = train(config, seed)
        save_checkpoint(train_state, returns, config, seed)
        wandb.finish()


if __name__ == "__main__":
    main()
