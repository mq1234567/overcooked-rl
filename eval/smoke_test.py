"""Smoke test: two random agents play one game of Overcooked (Cramped Room).

Checks that JaxMARL is installed, and shows the environment API you'll use
when writing your own PPO:

  env = jaxmarl.make(name, **kwargs)
  obs, state = env.reset(key)                              # obs: dict agent -> array
  obs, state, reward, done, info = env.step(key, state, actions)
    actions: dict agent -> int action
    reward / done: dicts agent -> value; done["__all__"] ends the episode
    info["shaped_reward"]: dense "helper" reward (e.g. +3 for putting an onion in a pot)

JAX is functional: the env has no hidden internal state. You pass `state` in
and get a new `state` back, and randomness comes from explicit PRNG keys.

Run:  python eval/smoke_test.py
"""

import jax

import jaxmarl
from jaxmarl.environments.overcooked import overcooked_layouts


def main():
    env = jaxmarl.make("overcooked", layout=overcooked_layouts["cramped_room"])
    print("agents:", env.agents)
    print("obs shape per agent:", env.observation_space(env.agents[0]).shape)
    print("num actions:", env.action_space(env.agents[0]).n)
    print("episode length:", env.max_steps)

    key = jax.random.PRNGKey(0)
    key, key_reset = jax.random.split(key)
    obs, state = env.reset(key_reset)

    # jit the step function once; first call compiles, later calls are fast
    step = jax.jit(env.step)

    total_reward, total_shaped, t = 0.0, 0.0, 0
    done = False
    while not done:
        key, key_step, *key_act = jax.random.split(key, 2 + env.num_agents)
        actions = {
            agent: env.action_space(agent).sample(k)
            for agent, k in zip(env.agents, key_act)
        }
        obs, state, reward, dones, info = step(key_step, state, actions)
        total_reward += float(reward["agent_0"])  # team reward: both agents get the same
        total_shaped += float(info["shaped_reward"]["agent_0"])
        done = bool(dones["__all__"])
        t += 1

    print(f"steps played: {t}")
    print(f"total sparse reward (20 per soup delivered): {total_reward}")
    print(f"total shaped reward for agent_0: {total_shaped}")


if __name__ == "__main__":
    main()
