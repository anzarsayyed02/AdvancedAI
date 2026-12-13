#P5 : Reinforcement Learning for Decision-Making Problems

print("Practical 5 Started...", flush=True)

import os as _practical_os
_practical_os.chdir(_practical_os.path.dirname(_practical_os.path.abspath(__file__)))

import random
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

from collections import deque

print("Gymnasium Version:", gym.__version__)
print("PyTorch Version:", torch.__version__)

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(1)


# ==========================================
# PART A: Q-LEARNING ON TAXI
# ==========================================

print("\n===== PART A: Q-LEARNING =====")

# Select Latest Available Taxi Environment

TAXI_ID = max(
    (k for k in gym.registry if k.startswith("Taxi-v")),
    key=lambda k: int(k.split("-v")[-1])
)

print("Environment:", TAXI_ID)

env = gym.make(TAXI_ID)

n_states = env.observation_space.n
n_actions = env.action_space.n

print("Total States:", n_states)
print("Total Actions:", n_actions)

print("\nAvailable Actions:")
print("0 = South")
print("1 = North")
print("2 = East")
print("3 = West")
print("4 = Pickup")
print("5 = Drop-off")


# Initialize Q-Table

Q = np.zeros(
    (n_states, n_actions)
)

alpha = 0.1
gamma = 0.99

epsilon = 1.0
eps_min = 0.01
eps_decay = 0.9995

episodes = 6000

rewards = []

print("\nQ-Table Shape:", Q.shape)


# Train Q-Learning Agent

print("\nTraining Taxi Agent...", flush=True)

for ep in range(episodes):

    state, _ = env.reset(seed=SEED + ep)

    total = 0
    done = False

    while not done:

        # Exploration and Exploitation

        if random.random() < epsilon:

            action = env.action_space.sample()

        else:

            action = int(np.argmax(Q[state]))

        next_state, reward, terminated, truncated, _ = (
            env.step(action)
        )

        # Bellman Equation

        target = (
            reward
            + gamma * np.max(Q[next_state])
            * (not terminated)
        )

        Q[state, action] += alpha * (
            target - Q[state, action]
        )

        state = next_state

        total += reward

        done = terminated or truncated

    epsilon = max(
        eps_min,
        epsilon * eps_decay
    )

    rewards.append(total)

    if (ep + 1) % 1000 == 0:

        print(
            f"Episode {ep + 1:5d} | "
            f"Average Reward: "
            f"{np.mean(rewards[-1000:]):.2f} | "
            f"Epsilon: {epsilon:.3f}",
            flush=True
        )

print("\nTaxi Agent Training Completed!")


# Plot Q-Learning Rewards

plt.figure(figsize=(8, 3.5))

moving_average = np.convolve(
    rewards,
    np.ones(100) / 100,
    mode="valid"
)

plt.plot(
    np.arange(100, episodes + 1),
    moving_average
)

plt.xlabel("Episode")

plt.ylabel("Reward (100-Episode Moving Average)")

plt.title("Q-Learning on " + TAXI_ID)

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# EVALUATE TAXI AGENT
# ==========================================

print("\nEvaluating Taxi Agent...")

test_rewards = []
steps = []
successes = []

for ep in range(100):

    s, _ = env.reset(seed=10000 + ep)

    done = False
    tot = 0
    n = 0

    while not done:

        action = int(np.argmax(Q[s]))

        s, r, term, trunc, _ = env.step(action)

        tot += r
        n += 1

        done = term or trunc

    test_rewards.append(tot)

    steps.append(n)

    successes.append(term and r == 20)


taxi_mean_reward = np.mean(test_rewards)

taxi_mean_steps = np.mean(steps)

taxi_success_rate = np.mean(successes)


print("\n===== TAXI TEST RESULTS =====")

print("Testing Episodes: 100")

print(
    f"Mean Reward: {taxi_mean_reward:.2f}"
)

print(
    f"Mean Steps: {taxi_mean_steps:.1f}"
)

print(
    f"Success Rate: {taxi_success_rate:.0%}"
)

env.close()


# ==========================================
# DISPLAY TAXI SIMULATION
# ==========================================

print("\n===== TAXI SIMULATION =====")

env_vis = gym.make(
    TAXI_ID,
    render_mode="ansi"
)

s, _ = env_vis.reset(seed=7)

print("\nInitial Taxi Position:")

print(env_vis.render())

done = False
n = 0

while not done:

    action = int(np.argmax(Q[s]))

    s, r, term, trunc, _ = env_vis.step(action)

    n += 1

    done = term or trunc

print("\nFinal Taxi Position:")

print(env_vis.render())

if term and r == 20:

    print("Passenger Delivered Successfully!")

else:

    print("Passenger Delivery Not Completed.")

print("Total Steps:", n)

print("Final Reward:", r)

env_vis.close()

print("\nPart A Completed Successfully!")


# ==========================================
# PART B: DEEP Q-NETWORK ON CARTPOLE
# ==========================================

print("\n===== PART B: DEEP Q-NETWORK =====")

env = gym.make("CartPole-v1")

obs_dim = env.observation_space.shape[0]

n_actions = env.action_space.n

print("Environment: CartPole-v1")

print("Observation Dimensions:", obs_dim)

print("Available Actions:", n_actions)

print("\nObservations:")
print("1. Cart Position")
print("2. Cart Velocity")
print("3. Pole Angle")
print("4. Pole Angular Velocity")


# ==========================================
# BUILD DEEP Q-NETWORK
# ==========================================

class QNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(obs_dim, 128),

            nn.ReLU(),

            nn.Linear(128, 128),

            nn.ReLU(),

            nn.Linear(128, n_actions)

        )

    def forward(self, x):

        return self.net(x)


# ==========================================
# EXPERIENCE REPLAY BUFFER
# ==========================================

class ReplayBuffer:

    def __init__(self, capacity=50000):

        self.buf = deque(maxlen=capacity)

    def push(self, *t):

        self.buf.append(t)

    def sample(self, n):

        s, a, r, s2, d = zip(
            *random.sample(self.buf, n)
        )

        return (

            torch.tensor(
                np.array(s),
                dtype=torch.float32
            ),

            torch.tensor(
                a,
                dtype=torch.long
            ),

            torch.tensor(
                r,
                dtype=torch.float32
            ),

            torch.tensor(
                np.array(s2),
                dtype=torch.float32
            ),

            torch.tensor(
                d,
                dtype=torch.float32
            )

        )


# Initialize Networks

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

policy_net = QNetwork()

target_net = QNetwork()

target_net.load_state_dict(
    policy_net.state_dict()
)

print("\n===== DQN MODEL =====")

print(policy_net)

print(
    "Model Parameters:",
    sum(p.numel() for p in policy_net.parameters())
)


# Optimizer and Hyperparameters

optimizer = optim.AdamW(
    policy_net.parameters(),
    lr=3e-4,
    amsgrad=True
)

memory = ReplayBuffer(20000)

GAMMA = 0.99

BATCH = 128

TAU = 0.005

eps = 1.0

EPS_MIN = 0.01

EPS_DECAY = 0.98

DQN_EPISODES = 500


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(net, n=5, seed0=9000):

    scores = []

    for k in range(n):

        s, _ = env.reset(seed=seed0 + k)

        done = False
        tot = 0

        while not done:

            with torch.no_grad():

                action = int(
                    net(
                        torch.tensor(
                            s,
                            dtype=torch.float32
                        )
                    ).argmax()
                )

            s, r, term, trunc, _ = env.step(action)

            tot += r

            done = term or trunc

        scores.append(tot)

    return np.mean(scores)


# ==========================================
# TRAIN DEEP Q-NETWORK
# ==========================================

print("\nTraining Deep Q-Network...", flush=True)

print("Total Training Episodes:", DQN_EPISODES)

episode_rewards = []

start = time.time()

best_score = -1

best_weights = None

for episode in range(1, DQN_EPISODES + 1):

    state, _ = env.reset(
        seed=SEED + episode
    )

    total = 0

    done = False

    while not done:

        # Exploration

        if random.random() < eps:

            action = env.action_space.sample()

        # Exploitation

        else:

            with torch.no_grad():

                action = int(

                    policy_net(

                        torch.tensor(
                            state,
                            dtype=torch.float32
                        )

                    ).argmax()

                )

        next_state, reward, terminated, truncated, _ = (
            env.step(action)
        )

        memory.push(
            state,
            action,
            reward,
            next_state,
            float(terminated)
        )

        state = next_state

        total += reward

        done = terminated or truncated


        # Train Using Replay Buffer

        if len(memory.buf) >= 500:

            s, a, r, s2, d = memory.sample(BATCH)

            q = policy_net(s).gather(
                1,
                a.unsqueeze(1)
            ).squeeze(1)

            with torch.no_grad():

                q_target = (
                    r
                    + GAMMA
                    * target_net(s2).max(1).values
                    * (1 - d)
                )

            loss = nn.functional.smooth_l1_loss(
                q,
                q_target
            )

            optimizer.zero_grad()

            loss.backward()

            nn.utils.clip_grad_value_(
                policy_net.parameters(),
                100
            )

            optimizer.step()


            # Soft Update Target Network

            with torch.no_grad():

                for tp, pp in zip(
                    target_net.parameters(),
                    policy_net.parameters()
                ):

                    tp.mul_(1 - TAU).add_(
                        TAU * pp
                    )


    # Reduce Exploration Rate

    eps = max(
        EPS_MIN,
        eps * EPS_DECAY
    )

    episode_rewards.append(total)


    # Save Best Model Checkpoint

    if episode % 25 == 0:

        score = evaluate(policy_net)

        if score >= best_score:

            best_score = score

            best_weights = copy.deepcopy(
                policy_net.state_dict()
            )


    # Display Training Progress

    if episode % 50 == 0:

        print(
            f"Episode {episode:3d}/{DQN_EPISODES} | "
            f"Mean Reward: "
            f"{np.mean(episode_rewards[-50:]):.1f} | "
            f"Greedy Eval: {score:.1f} | "
            f"Epsilon: {eps:.3f} | "
            f"Time: {time.time() - start:.0f}s",
            flush=True
        )


# Restore Best Model

policy_net.load_state_dict(best_weights)

print("\nBest Checkpoint Restored!")

print(
    "Best Greedy Evaluation Score:",
    best_score
)

print("DQN Training Completed Successfully!")


# ==========================================
# PLOT DQN TRAINING REWARDS
# ==========================================

plt.figure(figsize=(8, 3.5))

plt.plot(
    np.arange(1, DQN_EPISODES + 1),
    episode_rewards,
    alpha=0.4,
    label="Episode Reward"
)

plt.plot(
    np.arange(20, DQN_EPISODES + 1),
    np.convolve(
        episode_rewards,
        np.ones(20) / 20,
        mode="valid"
    ),
    label="20-Episode Average"
)

plt.axhline(
    500,
    color="grey",
    ls="--",
    label="Maximum (500)"
)

plt.xlabel("Episode")

plt.ylabel("Reward")

plt.title("DQN on CartPole-v1")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()


# ==========================================
# TEST TRAINED DQN AGENT
# ==========================================

print("\nTesting DQN Agent...")

test = []

for ep in range(20):

    s, _ = env.reset(seed=5000 + ep)

    done = False

    tot = 0

    while not done:

        with torch.no_grad():

            action = int(

                policy_net(

                    torch.tensor(
                        s,
                        dtype=torch.float32
                    )

                ).argmax()

            )

        s, r, term, trunc, _ = env.step(action)

        tot += r

        done = term or trunc

    test.append(tot)

    print(
        f"Test Episode {ep + 1}: "
        f"Reward = {tot}"
    )


mean_test_reward = np.mean(test)

print("\n===== CARTPOLE TEST RESULTS =====")

print("Testing Episodes: 20")

print("Test Rewards:", test)

print(
    f"Mean Test Reward: "
    f"{mean_test_reward:.1f}"
)

if mean_test_reward >= 475:

    print("CartPole Solved Criterion Achieved!")

else:

    print("CartPole Solved Criterion Not Achieved.")

env.close()

print("\nPart B Completed Successfully!")


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("\nPART A: Q-LEARNING")

print("Taxi Environment:", TAXI_ID)

print("Training Episodes:", episodes)

print("Testing Episodes: 100")

print(
    f"Mean Reward: {taxi_mean_reward:.2f}"
)

print(
    f"Mean Steps: {taxi_mean_steps:.1f}"
)

print(
    f"Success Rate: {taxi_success_rate:.0%}"
)


print("\nPART B: DEEP Q-NETWORK")

print("Environment: CartPole-v1")

print("Training Episodes:", DQN_EPISODES)

print("Testing Episodes: 20")

print(
    f"Best Evaluation Score: {best_score:.1f}"
)

print(
    f"Mean Test Reward: {mean_test_reward:.1f}"
)

print(
    "Solved:",
    "Yes" if mean_test_reward >= 475 else "No"
)

print("\n===================================")

print("\nPractical 5 Completed Successfully!")
