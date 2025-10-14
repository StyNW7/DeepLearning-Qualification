import os
import random
import collections
import time
from typing import Tuple, Deque, List

import numpy as np
import gymnasium as gym
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
ENV_ID = "LunarLander-v2"
SEED = 42
TOTAL_EPISODES = 1000          # number of training episodes
MAX_STEPS_PER_EPISODE = 1000
REPLAY_BUFFER_SIZE = 100_000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-3
INITIAL_EPSILON = 1.0
FINAL_EPSILON = 0.01
EPSILON_DECAY_EPISODES = 600   # linear decay length in episodes
TARGET_UPDATE_FREQ = 1000      # steps
WARMUP_STEPS = 1000            # fill replay buffer before training
SAVE_DIR = "./case08_dqn"
os.makedirs(SAVE_DIR, exist_ok=True)

# reproducibility
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------- UTIL: Replay Buffer ----------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: Deque = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        return states, actions.astype(np.int32), rewards.astype(np.float32), next_states, dones.astype(np.float32)

    def __len__(self):
        return len(self.buffer)

# ---------------- MODEL ----------------
def build_q_network(obs_shape: Tuple[int], n_actions: int) -> tf.keras.Model:
    inputs = keras.Input(shape=obs_shape)
    x = layers.Dense(256, activation="relu")(inputs)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(n_actions, activation="linear")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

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
        if np.random.rand() < epsilon:
            return self.env.action_space.sample()
        state_tensor = tf.convert_to_tensor(state[None, :], dtype=tf.float32)
        q_values = self.q_net(state_tensor)
        return int(tf.argmax(q_values[0]).numpy())

    @tf.function
    def train_step(self, states, actions, rewards, next_states, dones):
        # Compute target Q values
        # Q_target = r + gamma * max_a' Q_target(next_state, a') * (1 - done)
        next_q = self.target_q(next_states)
        max_next_q = tf.reduce_max(next_q, axis=1)
        target_q = rewards + (1.0 - dones) * GAMMA * max_next_q

        with tf.GradientTape() as tape:
            q_values = self.q_net(states)
            action_indices = tf.stack([tf.range(tf.shape(actions)[0]), actions], axis=1)
            q_for_actions = tf.gather_nd(q_values, action_indices)
            loss = self.loss_fn(target_q, q_for_actions)
        grads = tape.gradient(loss, self.q_net.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.q_net.trainable_variables))
        return loss

    def update_target_network(self):
        self.target_q.set_weights(self.q_net.get_weights())

# ---------------- TRAINING LOOP ----------------
def linear_epsilon(it_episode: int) -> float:
    if it_episode >= EPSILON_DECAY_EPISODES:
        return FINAL_EPSILON
    frac = it_episode / EPSILON_DECAY_EPISODES
    return INITIAL_EPSILON + frac * (FINAL_EPSILON - INITIAL_EPSILON)

def evaluate_policy(agent: DQNAgent, episodes=5) -> Tuple[float, float]:
    env = gym.make(ENV_ID, render_mode=None)
    returns = []
    lengths = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=SEED + ep)
        done = False
        total_rew = 0.0
        steps = 0
        while not done:
            action = agent.act(obs, epsilon=0.0)  # greedy
            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            obs = next_obs
            total_rew += reward
            steps += 1
            if steps > MAX_STEPS_PER_EPISODE:
                break
        returns.append(total_rew)
        lengths.append(steps)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))

def train():
    env = gym.make(ENV_ID)
    env.action_space.seed(SEED)
    obs, _ = env.reset(seed=SEED)
    n_actions = env.action_space.n
    obs_shape = env.observation_space.shape

    agent = DQNAgent(env)

    episode_rewards = []
    episode_lengths = []
    eval_rewards = []
    eval_stds = []
    losses = []

    # warm-up: fill replay with random actions
    print("Warming up replay buffer with random policy...")
    state, _ = env.reset(seed=SEED)
    for step in range(WARMUP_STEPS):
        action = env.action_space.sample()
        next_state, reward, term, trunc, info = env.step(action)
        done = term or trunc
        agent.replay.add(state, action, reward, next_state, done)
        state = next_state
        if done:
            state, _ = env.reset()

    print("Warmup done. Starting training loop...")
    for ep in range(1, TOTAL_EPISODES + 1):
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_len = 0
        epsilon = linear_epsilon(ep)
        done = False
        while not done:
            action = agent.act(obs, epsilon)
            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            agent.replay.add(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_reward += reward
            ep_len += 1
            agent.total_steps += 1

            # training step if enough samples
            if len(agent.replay) >= BATCH_SIZE:
                s_batch, a_batch, r_batch, ns_batch, d_batch = agent.replay.sample(BATCH_SIZE)
                s_batch = tf.convert_to_tensor(s_batch, dtype=tf.float32)
                ns_batch = tf.convert_to_tensor(ns_batch, dtype=tf.float32)
                a_batch = tf.convert_to_tensor(a_batch, dtype=tf.int32)
                r_batch = tf.convert_to_tensor(r_batch, dtype=tf.float32)
                d_batch = tf.convert_to_tensor(d_batch, dtype=tf.float32)
                loss = agent.train_step(s_batch, a_batch, r_batch, ns_batch, d_batch)
                losses.append(float(loss.numpy()))

            # update target network periodically
            if agent.total_steps % TARGET_UPDATE_FREQ == 0:
                agent.update_target_network()

            if ep_len >= MAX_STEPS_PER_EPISODE:
                break

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_len)

        # periodic evaluation
        if ep % 10 == 0:
            mean_ret, std_ret = evaluate_policy(agent, episodes=5)
            eval_rewards.append(mean_ret)
            eval_stds.append(std_ret)
            print(f"Episode {ep:4d} | EpReward {ep_reward:7.2f} | AvgReward(last10) {np.mean(episode_rewards[-10:]):7.2f} | Eval mean {mean_ret:7.2f} | Eps {epsilon:.3f} | Replay {len(agent.replay)}")
        else:
            if ep % 1 == 0:
                print(f"Episode {ep:4d} | EpReward {ep_reward:7.2f} | AvgReward(last10) {np.mean(episode_rewards[-10:]):7.2f} | Eps {epsilon:.3f} | Replay {len(agent.replay)}", end="\r")

        # save intermediate model
        if ep % 100 == 0:
            agent.q_net.save(os.path.join(SAVE_DIR, f"dqn_q_net_ep{ep}.h5"))

    env.close()

    # final save
    agent.q_net.save(os.path.join(SAVE_DIR, "dqn_q_net_final.h5"))
    agent.target_q.save(os.path.join(SAVE_DIR, "dqn_target_net_final.h5"))

    # plots
    os.makedirs(os.path.join(SAVE_DIR, "plots"), exist_ok=True)
    plt.figure(figsize=(10,5))
    plt.plot(episode_rewards, label="episode_reward")
    plt.xlabel("episode")
    plt.ylabel("reward")
    plt.title("Episode Reward")
    plt.legend()
    plt.savefig(os.path.join(SAVE_DIR, "plots", "episode_rewards.png"))
    plt.close()

    if losses:
        plt.figure(figsize=(10,5))
        plt.plot(losses, label="loss")
        plt.xlabel("train_step")
        plt.ylabel("loss")
        plt.title("Loss")
        plt.legend()
        plt.savefig(os.path.join(SAVE_DIR, "plots", "loss.png"))
        plt.close()

    print("Training finished. Models saved to", SAVE_DIR)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    start_time = time.time()
    train()
    print("Elapsed time: {:.2f} seconds".format(time.time() - start_time))