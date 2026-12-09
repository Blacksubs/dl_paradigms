import random
from collections import deque
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE_ROOT))
from visualization import save_line_chart


# ==========================================
# 3. REINFORCEMENT LEARNING (DQN on CartPole-v1)
# ==========================================
def run_reinforcement():
    print("\n--- 3. Reinforcement Learning (CartPole-v1) ---")
    env = gym.make("CartPole-v1")
    q_net = nn.Sequential(
        nn.Linear(env.observation_space.shape[0], 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, env.action_space.n)
    )
    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    memory = deque(maxlen=5000)
    gamma, epsilon = 0.99, 1.0
    episode_rewards = []

    for episode in range(120):
        state, _ = env.reset()
        total_reward, done = 0, False

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(torch.FloatTensor(state)).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            adj_reward = reward if not terminated else -10.0
            memory.append((state, action, adj_reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= 64:
                s_b, a_b, r_b, ns_b, d_b = zip(*random.sample(memory, 64))
                s_b = torch.from_numpy(np.asarray(s_b, dtype=np.float32))
                ns_b = torch.from_numpy(np.asarray(ns_b, dtype=np.float32))
                a_b = torch.LongTensor(a_b).unsqueeze(1)
                r_b, d_b = torch.FloatTensor(r_b), torch.FloatTensor(d_b)

                q_vals = q_net(s_b).gather(1, a_b).squeeze()
                with torch.no_grad():
                    target_q = r_b + gamma * q_net(ns_b).max(1)[0] * (1 - d_b)

                loss = nn.MSELoss()(q_vals, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        episode_rewards.append(total_reward)
        epsilon = max(0.05, epsilon * 0.97)
        if (episode + 1) % 40 == 0:
            print(f"Episode {episode+1}/120 | Reward: {total_reward:.0f} | Epsilon: {epsilon:.2f}")
    env.close()

    window = 10
    moving_average = [
        sum(episode_rewards[max(0, index - window + 1):index + 1])
        / len(episode_rewards[max(0, index - window + 1):index + 1])
        for index in range(len(episode_rewards))
    ]
    chart_path = save_line_chart(
        "reinforcement_episode_rewards.svg",
        "CartPole DQN Episode Rewards",
        "Episode",
        "Reward",
        list(range(1, len(episode_rewards) + 1)),
        {"Episode reward": episode_rewards, "10-episode average": moving_average},
        WORKSPACE_ROOT / "plots",
    )
    print(f"Saved chart: {chart_path}")


if __name__ == "__main__":
    run_reinforcement()