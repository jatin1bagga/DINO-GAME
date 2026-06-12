# 🦕 AI Dinosaur Game: System Architecture & Deep Reinforcement Learning Algorithms

This document provides an in-depth explanation of the **AI Dinosaur Game** project, detailing its software architecture, environment wrapping mechanism, and the reinforcement learning (RL) algorithms used to train the self-learning agent. 

---

## 1. System Architecture Overview

The system is split into two primary components:
1. **The Game Engine (Frontend):** A faithful HTML5 Canvas replica of the classic Chrome Dinosaur game (`game.html` and `antigravity.html`) running inside a Google Chrome browser.
2. **The Reinforcement Learning Agent (Backend):** A Python pipeline powered by PyTorch, responsible for processing states, predicting optimal actions using neural networks, and training on past experiences.

Communication between these two processes occurs in real time via **Selenium WebDriver**, which acts as a bridge.

```
+---------------------------------------------------------------------------------+
|                                 PYTHON BACKEND                                  |
|                                                                                 |
|   +-------------------+       State Vector       +--------------------------+   |
|   |                   | <----------------------- |                          |   |
|   |  DQN Agent        |                          |  ChromeDinoEnv (Wrapper) |   |
|   |  (PyTorch Neural  |                          |  - State Normalisation   |   |
|   |   Network)        | -----------------------> |  - Reward Shaping        |   |
|   +-------------------+        Action (A)        +--------------------------+   |
|             ^                                                 ^                 |
|             |                                                 |                 |
|      Optimises Policy                                   Sends Control           |
|             |                                             Commands              |
|             v                                                 v                 |
|   +-------------------+                                       |                 |
|   |  Replay Buffer    |                                       |                 |
|   |  (deque Memory)   |                                       |                 |
|   +-------------------+                                       |                 |
+---------------------------------------------------------------|-----------------+
                                                                |
                                                                | Selenium
                                                                | execute_script()
                                                                |
+---------------------------------------------------------------|-----------------+
|                                 CHROME BROWSER                v                 |
|                                                                                 |
|   +-------------------------------------------------------------------------+   |
|   |  HTML5 Canvas Game (game.html / antigravity.html)                       |   |
|   |                                                                         |   |
|   |  * window.resetGame() -> Initialises obstacles, score, dino physics     |   |
|   |  * window.stepGame(action, frames) -> Runs tick loop, updates rendering |   |
|   |  * window.GAME_STATE -> Exposes position, dimensions, obstacle distance |   |
|   +-------------------------------------------------------------------------+   |
+---------------------------------------------------------------------------------+
```

### The Selenium Bridge Protocol
Instead of running an expensive computer vision model (which would capture raw screenshots and process them via Convolutional Neural Networks), this project runs a **feature-based** RL agent. The JavaScript game engine tracks physical coordinates of the dinosaur and obstacles in its internal update loop. 

* **State Retrieval:** Every `env.step()`, Selenium runs a synchronous script `return window.stepGame(action, frames)`. The browser executes the game simulation for a specified number of frames (default 4), renders the updated frame, and returns a JSON object containing raw measurements.
* **Control Delivery:** The `action` variable is passed directly as a parameter to the JS engine (`0 = Idle`, `1 = Jump / Flip Gravity`, `2 = Crouch`).

---

## 2. Environment Design & State Space

### 2.1 Standard Dino Game (`game.html`)
The standard environment receives a 8-dimensional state vector from the browser. Each dimension is normalized to a value in the range $[0, 1]$ (or $[0, 2]$ to handle clipping safely) to ensure numerical stability during neural network forward passes:

| Index | Feature Code Name | Physical Meaning | Mathematical Normalisation Formula |
| :---: | :--- | :--- | :--- |
| **0** | `dist_to_next` | Horizontal distance to the oncoming obstacle | $\text{Distance} \div \text{Canvas Width } (1200\text{px})$ |
| **1** | `obs_width` | Width of the oncoming obstacle | $\text{Width} \div \text{Max Normalised Width } (80\text{px})$ |
| **2** | `obs_height` | Height of the oncoming obstacle | $\text{Height} \div \text{Ground Level Height } (246\text{px})$ |
| **3** | `obs_type` | Discrete type classification of the obstacle | $0.0 = \text{Cactus}, \,\, 1.0 = \text{Bird (Pterodactyl)}$ |
| **4** | `bird_height` | Flight altitude of the bird above ground | $\text{Flight Height} \div \text{Ground Level Height } (246\text{px})$ |
| **5** | `speed` | Current velocity of the game scrolling | $\text{Speed} \div \text{Max Terminal Speed } (22\text{px/frame})$ |
| **6** | `dino_y` | Dinosaur's altitude above the ground | $\max(0, (\text{Ground Y} - \text{Dino Y}) \div \text{Ground Y})$ |
| **7** | `is_crouching` | Crouch state indicator | $1.0 = \text{Crouching}, \,\, 0.0 = \text{Not Crouching}$ |

### 2.2 Antigravity Dino Game (`antigravity.html`)
The Antigravity variant presents a different physical system where the dinosaur doesn't jump; instead, it **flips gravity** using `Action 1`, transitioning between running on the floor and the ceiling. Obstacles can spawn on either surface. To handle this complexity, the state vector is expanded to **10 dimensions** by appending:

| Index | Feature Code Name | Physical Meaning | Normalisation Formula / Range |
| :---: | :--- | :--- | :--- |
| **8** | `gravity_dir` | Active direction of gravity | $1.0 = \text{Normal (downward)}, \,\, 0.0 = \text{Inverted (upward)}$ |
| **9** | `time_since_flip`| Number of frames elapsed since gravity was last flipped | $\min(\text{Frames}, 300) \div 300.0$ |

---

## 3. Reward Function Design

Reinforcement learning agents learn via trial-and-error by maximizing cumulative rewards. Choosing an appropriate reward signal is crucial: a reward that is too sparse leads to slow convergence, while an overly complex shaped reward can cause unwanted behaviors (known as reward hacking).

This project uses a shaped reward function designed to balance simple survival with active obstacle clearing:

$$\mathcal{R}_t = \mathcal{R}_{\text{survive}} + \mathcal{R}_{\text{clear}} + \mathcal{R}_{\text{collision}} + \mathcal{R}_{\text{adaptation}}$$

1. **Step Survival Reward ($\mathcal{R}_{\text{survive}} = +0.1$):** Given at every step the dinosaur remains alive. This encourages the agent to prioritize long-term survival.
2. **Obstacle Clearance Reward ($\mathcal{R}_{\text{clear}} = +5.0$):** A large positive reward triggered when an obstacle's trailing edge passes behind the dinosaur's horizontal coordinate. This provides a direct signal for successful jumps or crouches.
3. **Collision Penalty ($\mathcal{R}_{\text{collision}} = -10.0$):** A heavy penalty applied when a collision is detected. This immediately terminates the episode and penalizes the action sequence that led to the crash.
4. **Antigravity Adaptation Bonus ($\mathcal{R}_{\text{adaptation}} = +0.05$):** Applied only in Antigravity mode. When gravity flips, the agent receives this small extra survival bonus during the subsequent 60 frames, helping it learn to stabilize on the opposite surface.

---

## 4. Reinforcement Learning Core Algorithms

The agent is trained using a **Double Dueling Deep Q-Network (Double Dueling DQN)**, which combines several key algorithms from modern deep reinforcement learning.

### 4.1 Tabular Q-Learning to Deep Q-Networks (DQN)
In traditional Q-learning, we maintain a lookup table $Q(s, a)$ representing the expected future discounted reward of taking action $a$ in state $s$:

$$Q(s, a) = \mathbb{E} \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;\middle|\; s_t=s, a_t=a \right]$$

where $\gamma \in [0, 1)$ is the discount factor. The table is updated using the Bellman Optimality Equation:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

However, because the Dino game state space contains continuous coordinates (distance, speed, dinosaur height), a tabular lookup is impractical. A Deep Q-Network (DQN) solves this by replacing the lookup table with a neural network parameterised by weights $\theta$:

$$Q(s, a; \theta) \approx Q^*(s, a)$$

The network takes the 8-dimensional (or 10-dimensional) state vector as input and outputs $3$ scalar values corresponding to the predicted Q-value for each action: `[Q(s, Idle), Q(s, Jump), Q(s, Crouch)]`.

```
                  +-------------------------+
                  | Input State Vector (s)  |  (Dim: 8 or 10)
                  +-------------------------+
                               |
                               v
                     +-------------------+
                     |  Neural Network   |  (Weights: θ)
                     +-------------------+
                               |
            +------------------+------------------+
            |                  |                  |
            v                  v                  v
      +-----------+      +-----------+      +-----------+
      | Q(s,Idle) |      | Q(s,Jump) |      |Q(s,Crouch)|
      +-----------+      +-----------+      +-----------+
```

---

### 4.2 Dueling Network Architecture
Standard DQNs estimate action-values $Q(s, a)$ directly. However, in many states, the choice of action has no major impact on the outcome. For example, when the dinosaur is far away from an obstacle, the actions `Idle` and `Crouch` yield similar survival prospects. 

Dueling DQN (Wang et al., 2016) addresses this by splitting the neural network's final layers into two separate streams:
1. **Value Stream $V(s; \theta, \beta)$:** Computes the state-value, indicating how good it is to be in state $s$.
2. **Advantage Stream $A(s, a; \theta, \alpha)$:** Computes the relative advantage of taking action $a$ compared to other actions.

```
                               +-------------------+
                               | Shared Features   |  (Dim: 256)
                               +-------------------+
                                 /               \
                                /                 \
                               v                   v
                     +-------------------+   +--------------------+
                     |   Value Stream    |   |  Advantage Stream  |
                     |     V(s; θ, β)    |   |    A(s, a; θ, α)   |
                     +-------------------+   +--------------------+
                               |                       |
                               | (Dim: 1)              | (Dim: 3)
                               \                       /
                                \                     /
                                 v                   v
                               +-----------------------+
                               |   Combined Q-Values   |
                               |      Q(s, a; θ)       |
                               +-----------------------+
```

To construct the final Q-value, the streams are combined. A simple addition $Q(s, a) = V(s) + A(s, a)$ is unidentifiable (meaning there are infinite combinations of $V$ and $A$ that result in the same $Q$). To resolve this, we subtract the mean of the advantages across all actions:

$$Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left( A(s, a; \theta, \alpha) - \frac{1}{|\mathcal{A}|} \sum_{a' \in \mathcal{A}} A(s, a'; \theta, \alpha) \right)$$

This forces the advantage stream to have a mean of zero, identifying $V(s)$ as the true state-value and stabilizing the learning process.

---

### 4.3 Double DQN (DDQN)
In a standard DQN, the target Q-value is calculated as:

$$Y_t^{\text{DQN}} = r + \gamma \max_{a} Q(s', a; \theta^-)$$

where $\theta^-$ represents the weights of the target network. The $\max_a$ operator uses the same target network weights to both **select** and **evaluate** the best action. This double dependency introduces a positive maximization bias, leading the agent to overestimate Q-values and causing training instability.

Double DQN (Hasselt et al., 2015) decouples the action selection from the action evaluation by using two networks:
1. Use the **Online Network** ($\theta$) to **select** the greedy action that maximizes the Q-value in the next state:
   $$a^* = \arg\max_{a} Q(s', a; \theta)$$
2. Use the **Target Network** ($\theta^-$) to **evaluate** the Q-value of that selected action:
   $$Y_t^{\text{DoubleDQN}} = r + \gamma Q(s', a^*; \theta^-)$$

The loss function minimizes the difference between the online network's prediction and the Double DQN target:

$$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \mathcal{H} \left( Y_t^{\text{DoubleDQN}} - Q(s, a; \theta) \right) \right]$$

where $\mathcal{H}$ is the **Huber Loss** (Smooth L1 Loss). Huber loss behaves like Mean Squared Error (MSE) for small errors, but switches to Mean Absolute Error (MAE) for large errors, preventing gradient explosions caused by outlier transitions:

$$\mathcal{H}(x) = \begin{cases} 0.5 x^2 & \text{if } |x| \le 1 \\ |x| - 0.5 & \text{otherwise} \end{cases}$$

---

### 4.4 Experience Replay
In standard online reinforcement learning, the agent updates its weights using consecutive transitions $(s_t, a_t, r_t, s_{t+1})$ as they occur. This approach has two main limitations:
1. **Temporal Correlation:** Consecutive frames are highly correlated, violating the assumption of independent and identically distributed (i.i.d.) data required by gradient descent algorithms.
2. **Rapid Forgetting:** Rare transitions (such as jumping over a fast-moving bird at night) are observed once and immediately discarded.

To address this, we use an **Experience Replay Buffer** (implemented as a double-ended queue `collections.deque` with a capacity of 50,000 transitions).
* **Insertion:** During gameplay, transitions are continuously added to the buffer. Once the capacity limit is reached, the oldest transitions are automatically discarded.
* **Mini-batch Sampling:** At each training step, the agent samples a random batch (default $64$) of transitions from the buffer. Sampling randomly breaks the temporal correlation between consecutive states, ensuring stable updates.

---

### 4.5 Epsilon-Greedy Exploration
To find optimal actions, the agent must balance **exploration** (trying new actions to gather information) with **exploitation** (choosing the actions it currently believes are best).

We implement this trade-off using an **$\epsilon$-greedy policy**:

$$\pi(a | s) = \begin{cases} \text{random action from } \mathcal{A} & \text{with probability } \epsilon \\ \arg\max_{a} Q(s, a; \theta) & \text{with probability } 1 - \epsilon \end{cases}$$

During training, $\epsilon$ starts at $1.0$ (fully random action selection) and decays exponentially after each episode:

$$\epsilon_{e+1} = \max(\epsilon_{\text{min}}, \epsilon_e \times \epsilon_{\text{decay}})$$

Using a decay factor of $0.995$ and a minimum value of $0.01$:
* **Early Phase (Ep 0–200):** The agent behaves randomly, filling the experience replay buffer with diverse states and outcomes.
* **Mid Phase (Ep 200–600):** Epsilon decreases, causing the agent to rely more on its neural network predictions while still exploring occasionally.
* **Late Phase (Ep 1000+):** Epsilon reaches its minimum of $0.01$. The agent plays deterministically, exploiting its learned policy to achieve high scores.

---

## 5. Codebase Walkthrough

### 5.1 The Neural Networks (`src/ai/neural_network.py`)
This file defines both standard feed-forward and dueling architectures. Let's look at the forward pass of the dueling network:

```python
class DuelingDQN(nn.Module):
    def __init__(self, state_size: int = 8, n_actions: int = 3):
        super().__init__()
        # Shared feature extraction layer
        self.feature = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
        )
        # Value stream V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        # Advantage stream A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )
        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features   = self.feature(x)
        value      = self.value_stream(features)       # Shape: (batch, 1)
        advantages = self.advantage_stream(features)   # Shape: (batch, n_actions)
        
        # Combine: Q = V + (A - mean(A))
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values
```

### 5.2 The Training Step (`src/ai/dqn_agent.py`)
Here is the implementation of the core Double DQN loss calculation:

```python
def train_step(self) -> Optional[float]:
    if not self.replay_buffer.is_ready(self.min_replay_size):
        return None  # Wait until buffer contains enough transitions

    # Sample batch: size 64
    states, actions, rewards, next_states, dones = self.replay_buffer.sample(
        self.batch_size, device=self.device
    )

    # 1. Current predictions: Q(s, a; θ)
    current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # 2. Target calculations using Double DQN
    with torch.no_grad():
        # Step A: Choose optimal action in state s' using Online network (θ)
        next_actions = self.online_net(next_states).argmax(dim=1)
        
        # Step B: Evaluate the action value using Target network (θ-)
        next_q = self.target_net(next_states).gather(
            1, next_actions.unsqueeze(1)
        ).squeeze(1)
        
        # Step C: Compute the Bellman target
        target_q = rewards + self.gamma * next_q * (1.0 - dones)

    # Compute Smooth L1 (Huber) loss
    loss = F.smooth_l1_loss(current_q, target_q)

    # Backpropagation
    self.optimizer.zero_grad()
    loss.backward()
    
    # Clip gradients to prevent gradient explosion
    torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
    self.optimizer.step()

    # Sync target network weights periodically
    if self.step_count % self.target_sync_freq == 0:
        self.target_net.load_state_dict(self.online_net.state_dict())

    return loss.item()
```

### 5.3 Browser Simulation Step (`src/env/chrome_env.py`)
This snippet shows how Python interfaces with the browser via Selenium:

```python
def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
    # Execute stepGame script in the browser, passing action and frames to skip
    gs = self.driver.execute_script(
        f"return window.stepGame({action}, {self.frames_per_step});"
    )
    
    # Process features and normalise
    state = self._extract_state(gs)
    
    # Shape reward
    done = bool(gs.get("gameOver", False))
    reward = self.REWARD_COLLISION if done else self.REWARD_SURVIVE
    if gs.get("clearedObstacle", False):
        reward += self.REWARD_CLEAR  # +5.0 bonus for passing obstacles
        
    return state, reward, done, {"score": gs.get("score", 0)}
```

---

## 6. Training Dynamics & Results

During a typical training run (e.g., 2000 episodes), the agent transitions through several stages:

```
Score
  ^
  |                                                  / (Consistent High Scores)
  |                                                 /
  |                                     +----------+
  |                                    /
  |                         +---------+  (Handles bird heights and fast obstacles)
  |                        /
  |             +---------+  (Successfully clears early ground cacti)
  |            /
  |  +--------+  (Random movements, high collision rate)
  |  |
  +--------------------------------------------------------------> Episode
     0        200        500        800        1200
```

1. **Episode 0–100 (Exploration Phase):** The agent moves randomly ($\epsilon \approx 1.0$) and usually hits the first cactus. The replay buffer begins accumulating basic state-action pairs.
2. **Episode 100–300 (Basic Jumping):** Epsilon decays below $0.5$. The network begins recognizing the correlation between `dist_to_next` and the necessity of the `Jump` action.
3. **Episode 300–600 (Obstacle Clearing):** The agent achieves basic proficiency. It consistently clears single cacti and begins learning to time jumps for double/triple cactus setups.
4. **Episode 600–1000 (Speed & Height Adaptation):** The game speed increases over time. The agent learns to jump earlier at higher speeds and starts crouching to pass under high flying birds.
5. **Episode 1000+ (Mastery):** Epsilon reaches $0.01$. The agent plays with high precision, successfully navigating day/night cycles and complex, high-speed obstacle sequences.

---

## 7. Hyperparameter Configurations

To train the model effectively, several key hyperparameters are tuned:

* **Learning Rate ($\alpha = 10^{-3}$):** Balances training speed and stability. A higher rate can cause performance to degrade, while a lower rate slows down learning.
* **Discount Factor ($\gamma = 0.99$):** Determines how much weight the agent gives to future rewards. A value of $0.99$ means the agent prioritizes long-term survival over immediate steps.
* **Epsilon Decay ($\epsilon_{\text{decay}} = 0.995$):** Controls how quickly the agent shifts from exploration to exploitation.
* **Batch Size ($64$):** The number of transitions sampled from the replay buffer for each training step.
* **Target Sync Frequency ($1000$ steps):** The number of steps between copying the online network's weights to the target network. This delay helps stabilize training targets.
