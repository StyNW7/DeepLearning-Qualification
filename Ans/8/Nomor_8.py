import os
import random
import collections
import time
from typing import Tuple, Deque

import numpy as np
import gymnasium as gym
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


# ---------------- CONFIG ----------------


ENV_ID = "LunarLander-v3"  # Versi ter-update, kalo pakai versi-2 udah deprecated
SEED = 42
TOTAL_EPISODES = 500
MAX_STEPS_PER_EPISODE = 1000
REPLAY_BUFFER_SIZE = 100_000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-3
INITIAL_EPSILON = 1.0
FINAL_EPSILON = 0.05
EPSILON_DECAY_EPISODES = 400
TARGET_UPDATE_FREQ = 1000
WARMUP_STEPS = 1000
SAVE_DIR = "./case08_dqn"
os.makedirs(SAVE_DIR, exist_ok=True)


# reproducibility
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)


# ---------------- REPLAY BUFFER ----------------


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: Deque = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        return (
            states.astype(np.float32),
            actions.astype(np.int32),
            rewards.astype(np.float32),
            next_states.astype(np.float32),
            dones.astype(np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------- Q-NET ----------------


def build_q_network(obs_shape: Tuple[int], n_actions: int) -> tf.keras.Model:
    inputs = keras.Input(shape=obs_shape)
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(n_actions, activation="linear")(x)
    return keras.Model(inputs=inputs, outputs=outputs)


# ---------------- AGENT ----------------

class DQNAgent:
    def __init__(self, env: gym.Env):
        self.env = env
        obs_shape = env.observation_space.shape
        self.n_actions = env.action_space.n
        self.q_net = build_q_network(obs_shape, self.n_actions)
        self.target_q = build_q_network(obs_shape, self.n_actions)
        self.target_q.set_weights(self.q_net.get_weights())
        self.optimizer = keras.optimizers.Adam(learning_rate=LR)
        self.loss_fn = keras.losses.Huber()
        self.replay = ReplayBuffer(REPLAY_BUFFER_SIZE)
        self.total_steps = 0

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action selection"""
        if np.random.rand() < epsilon:
            return self.env.action_space.sample()
        state_tensor = tf.convert_to_tensor(state[None, :], dtype=tf.float32)
        q_values = self.q_net(state_tensor)
        return int(tf.argmax(q_values[0]).numpy())

    @tf.function
    def train_step(self, states, actions, rewards, next_states, dones):
        next_q = self.target_q(next_states)
        max_next_q = tf.reduce_max(next_q, axis=1)
        target_q = rewards + (1.0 - dones) * GAMMA * max_next_q

        with tf.GradientTape() as tape:
            q_values = self.q_net(states)
            indices = tf.stack([tf.range(tf.shape(actions)[0]), actions], axis=1)
            chosen_q = tf.gather_nd(q_values, indices)
            loss = self.loss_fn(target_q, chosen_q)

        grads = tape.gradient(loss, self.q_net.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q_net.trainable_variables))
        return loss

    def update_target_network(self):
        self.target_q.set_weights(self.q_net.get_weights())


# ---------------- UTIL ----------------


def linear_epsilon(it_episode: int) -> float:
    if it_episode >= EPSILON_DECAY_EPISODES:
        return FINAL_EPSILON
    frac = it_episode / EPSILON_DECAY_EPISODES
    return INITIAL_EPSILON + frac * (FINAL_EPSILON - INITIAL_EPSILON)


def evaluate_policy(agent: DQNAgent, episodes=5) -> Tuple[float, float]:
    env = gym.make(ENV_ID)
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=SEED + ep)
        done = False
        total_reward = 0
        while not done:
            action = agent.act(obs, epsilon=0.0)
            next_obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            total_reward += reward
            obs = next_obs
        returns.append(total_reward)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))


# ---------------- TRAINING ----------------


def train():
    env = gym.make(ENV_ID)
    env.action_space.seed(SEED)
    obs, _ = env.reset(seed=SEED)
    agent = DQNAgent(env)

    episode_rewards, episode_lengths, eval_rewards, losses = [], [], [], []
    state, _ = env.reset(seed=SEED)

    print("Warming up replay buffer with random actions...")
    for _ in range(WARMUP_STEPS):
        action = env.action_space.sample()
        next_state, reward, term, trunc, _ = env.step(action)
        done = term or trunc
        agent.replay.add(state, action, reward, next_state, done)
        state = next_state if not done else env.reset()[0]
    print("Warm-up done. Starting training...\n")

    for ep in range(1, TOTAL_EPISODES + 1):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_len = 0
        epsilon = linear_epsilon(ep)
        done = False

        while not done:
            action = agent.act(obs, epsilon)
            next_obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            agent.replay.add(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            ep_len += 1
            agent.total_steps += 1

            # Training step
            if len(agent.replay) >= BATCH_SIZE:
                s, a, r, ns, d = agent.replay.sample(BATCH_SIZE)
                s = tf.convert_to_tensor(s, dtype=tf.float32)
                ns = tf.convert_to_tensor(ns, dtype=tf.float32)
                a = tf.convert_to_tensor(a, dtype=tf.int32)
                r = tf.convert_to_tensor(r, dtype=tf.float32)
                d = tf.convert_to_tensor(d, dtype=tf.float32)
                loss = agent.train_step(s, a, r, ns, d)
                losses.append(float(loss.numpy()))

            # Update target network
            if agent.total_steps % TARGET_UPDATE_FREQ == 0:
                agent.update_target_network()

            if ep_len >= MAX_STEPS_PER_EPISODE:
                break

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_len)

        # Log progress
        if ep % 10 == 0:
            eval_mean, eval_std = evaluate_policy(agent)
            eval_rewards.append(eval_mean)
            print(
                f"Ep {ep:03d} | Reward {ep_reward:7.2f} | Avg(10) {np.mean(episode_rewards[-10:]):7.2f} | Eval {eval_mean:7.2f} | Eps {epsilon:.3f} | Replay {len(agent.replay)}"
            )
        else:
            print(
                f"Ep {ep:03d} | Reward {ep_reward:7.2f} | Avg(10) {np.mean(episode_rewards[-10:]):7.2f} | Eps {epsilon:.3f} | Replay {len(agent.replay)}",
                end="\r",
            )

        # Save checkpoint
        if ep % 100 == 0:
            agent.q_net.save(os.path.join(SAVE_DIR, f"dqn_q_net_ep{ep}.h5"))

    # Final save
    agent.q_net.save(os.path.join(SAVE_DIR, "dqn_q_net_final.h5"))
    agent.target_q.save(os.path.join(SAVE_DIR, "dqn_target_q_final.h5"))

    # Plot rewards
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, label="Training reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Lunar Lander DQN Training")
    plt.legend()
    plt.savefig(os.path.join(SAVE_DIR, "rewards.png"))
    plt.close()

    # Plot loss
    if losses:
        plt.figure(figsize=(10, 5))
        plt.plot(losses, label="Loss")
        plt.xlabel("Training Step")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.legend()
        plt.savefig(os.path.join(SAVE_DIR, "loss.png"))
        plt.close()

    print("\nTraining complete. Models and plots saved to:", SAVE_DIR)


# ---------------- MAIN ----------------


if __name__ == "__main__":
    start = time.time()
    train()
    print(f"\nElapsed time: {time.time() - start:.2f} seconds")