# Lab 5: Reinforcement Learning

## Aim
To Study Reinforcement Learning - Calculating Reward, Discounted Reward, Calculating Optimal quantities, Implementing Q Learning, Setting up an Optimal Action.

## Short Explanation
Reinforcement Learning is a type of machine learning where an agent learns to make decisions by interacting with an environment to maximize cumulative reward.
* **Calculating Reward:** Feedback representing action quality.
* **Discounted Reward:** Using a discount factor ($\gamma$) to weigh immediate rewards higher than future ones.
* **Optimal Quantities:** The optimal policy maximizes expected cumulative rewards.
* **Q-Learning:** A model-free algorithm learning action-value functions ($Q(s, a)$) to identify state-action quality.

---

## Jupyter Notebook Cells

### Cell 1: Simple Transition Q-Learning (First Program)
```python
import numpy as np

# Q-learning parameters
alpha = 0.1 # learning rate
gamma = 0.9 # discount factor

# Q-table initialization
num_states = 5
num_actions = 3
Q = np.zeros((num_states, num_actions))

# Example transition
current_state = 0
action = 1
next_state = 2
reward = 1

# Q-learning update
Q[current_state, action] += alpha * (reward + gamma * np.max(Q[next_state, :]) - Q[current_state, action])

# Optimal action in a given state
optimal_action = np.argmax(Q[current_state, :])
```

### Cell 2: Setup Environment and Reward Matrix (Second Program)
```python
import numpy as np

# Environment definition
num_states = 6
num_actions = 2

# Define the Q-table
Q = np.zeros((num_states, num_actions))

# Define the reward matrix (rows: current state, columns: actions)
R = np.array([
 [-1, -1], # state 0
 [-1, -1], # state 1
 [-1, -1], # state 2
 [-1, -1], # state 3
 [-1, -1], # state 4
 [10, -1] # state 5 (goal state)
])

# Parameters
alpha = 0.1 # learning rate
gamma = 0.9 # discount factor
epsilon = 0.1 # exploration-exploitation trade-off
```

### Cell 3: Run Q-Learning Training Loop
```python
# Q-learning
num_episodes = 1000

for episode in range(num_episodes):
    current_state = np.random.randint(0, num_states - 1) # starting state
    while current_state != 5: # goal state
        # Exploration-exploitation trade-off
        if np.random.uniform(0, 1) < epsilon:
            action = np.random.randint(0, num_actions) # explore
        else:
            action = np.argmax(Q[current_state, :]) # exploit
        
        next_state = action if action == 1 else current_state + 1 # simple transition
        reward = R[current_state, action]
        
        # Q-learning update
        Q[current_state, action] += alpha * (reward + gamma * np.max(Q[next_state, :]) - Q[current_state, action])
        current_state = next_state
```

### Cell 4: Retrieve Optimal Policy
```python
# Optimal policy
optimal_policy = np.argmax(Q, axis=1)

print("Optimal Policy:")
print(optimal_policy)
```
