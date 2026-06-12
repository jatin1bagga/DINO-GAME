# <p align="center">🦕 Chrome Dino AI: Self-Learning Reinforcement Learning Agent</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python Version" />
  <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Selenium-43B02A?style=for-the-badge&logo=Selenium&logoColor=white" alt="Selenium" />
  <img src="https://img.shields.io/badge/Chrome-4285F4?style=for-the-badge&logo=Google-Chrome&logoColor=white" alt="Chrome Browser" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <b>A state-of-the-art Dueling Double Deep Q-Network (Double Dueling DQN) agent that learns to master the classic Chrome Dinosaur game from scratch. Powered by PyTorch and bridged to Chrome via Selenium.</b>
</p>

---

## 🚀 Key Features

*   🧠 **Advanced RL Architecture**: Implements **Dueling Double DQN (DDQN)** with an **Experience Replay Buffer** (50k transition limit) and target network synchronization.
*   🌐 **Direct Browser Interaction**: Employs **Selenium WebDriver** to drive a local HTML5 Canvas replica, extracting precise real-time game physics states directly via JavaScript.
*   🌀 **Antigravity Mode**: A mind-bending variant where the Dino flips gravity between floor and ceiling, featuring specialized reward shaping and an expanded state space.
*   📈 **Live Visualization**: Plots real-time training progress, moving average scores, and epsilon decay curves using Matplotlib.
*   🎮 **Interactive Human Play**: Includes a play-along CLI option to let humans test their skills against the AI's high scores.

---

## ⚙️ How It Works (System Architecture)

Rather than using slow, computationally expensive computer vision (CNNs) on raw screenshots, this project utilizes a high-frequency **state-feature bridge**. The JavaScript game engine tracks physical coordinates of the Dino and incoming obstacles, feeding them directly to the PyTorch neural network:

```unicode
  +-----------------------------------------------------------------------+
  |                           PYTHON BACKEND                              |
  |                                                                       |
  |   +-------------------+    State Vector (8-10D)   +---------------+   |
  |   |    DQN Agent      | <------------------------ |               |   |
  |   |   (PyTorch NN)    |                           |  Selenium     |   |
  |   +-------------------+                           |  Environment  |   |
  |             |                                     |    Wrapper    |   |
  |      Selects Action (A)                           |  (chrome_env) |   |
  |             +-----------------------------------> |               |   |
  +---------------------------------------------------|---------------+
                                                      |
                                                      |  window.stepGame(action)
                                                      v  (via WebDriver execute_script)
  +-----------------------------------------------------------------------+
  |                           CHROME BROWSER                              |
  |                                                                       |
  |     +-----------------------------------------------------------+     |
  |     |  HTML5 Canvas Game (game.html / antigravity.html)         |     |
  |     +-----------------------------------------------------------+     |
  +-----------------------------------------------------------------------+
```

---

## 📦 Project Structure

```text
DINO GAME/
├── game.html                  ← Standard Chrome Dino replica
├── antigravity.html           ← Inverted gravity variant
├── main.py                    ← Application entry point (CLI Router)
├── requirements.txt           ← Project dependencies
├── setup_venv.bat             ← One-click Windows setup script
│
├── src/
│   ├── env/
│   │   └── chrome_env.py      ← Selenium environment wrapper
│   ├── ai/
│   │   ├── neural_network.py  ← PyTorch Dueling DQN architectures
│   │   ├── replay_buffer.py   ← Experience replay queue (deque)
│   │   └── dqn_agent.py       ← Core agent decision & learning step logic
│   ├── training/
│   │   ├── trainer.py         ← Training loops & checkpoint manager
│   │   └── plotter.py         ← Live & static graphing utility
│   └── antigravity/
│       └── antigravity_env.py ← Custom environment for gravity-flip mode
│
├── models/
│   ├── best_model.pth         ← Saved checkpoint of highest score
│   ├── final_model.pth        ← Model saved at completion
│   └── checkpoints/           ← Periodic saves (every 50 episodes)
├── logs/
│   └── training_stats.csv     ← CSV metrics tracker (Score, Loss, Epsilon)
└── graphs/
    └── performance.png        ← Saved static training progress chart
```

---

## 🛠️ Quick Setup (Windows)

Ensure you have **Python 3.9+** and **Google Chrome** installed.

### Option A: Automatic Setup (Recommended)
Double-click `setup_venv.bat` to create a virtual environment, activate it, and install all dependencies automatically.

### Option B: Manual Setup
```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.venv\Scripts\activate

# 3. Install packages
pip install -r requirements.txt
```

---

## 🎮 How to Play & Train

Always ensure your virtual environment is active (`.venv\Scripts\activate`) before running commands.

### 1. Train the Agent
```bash
# Watch the Dino learn in real-time
python main.py train

# Run headless (much faster training, no browser window)
python main.py train --headless

# Train for a specific duration
python main.py train --episodes 3000

# Resume training from a previous checkpoint
python main.py train --resume models/checkpoints/ep_01000.pth
```

### 2. Watch a Trained AI Play
```bash
# Run the best saved model with zero exploration (deterministic mode)
python main.py watch --model models/best_model.pth --episodes 5
```

### 3. Play Yourself (Human Mode)
```bash
# Test your reflexes on the replica canvas!
python main.py play
```
*Controls: `SPACE` / `UP Arrow` = Jump, `DOWN Arrow` = Crouch.*

### 4. Play/Train in Antigravity Mode
```bash
# Train the gravity-flipping agent
python main.py antigravity

# Watch the trained antigravity agent
python main.py antigravity --watch --model models/best_model.pth
```

---

## 📈 Agent Training Progression

Here is what to expect as the AI trains:

| Phase | Epochs | Agent Behavior |
| :---: | :---: | :--- |
| 👶 **Derpy Dino** | `0 - 100` | Explores randomly ($\epsilon \approx 1.0$). Constantly crashes into the first cactus. |
| 🚶 **Toddler Step** | `100 - 300` | Begins to coordinate jumping distance. Clears single cacti occasionally. |
| 🏃 **Competent Runner** | `300 - 600` | Reliably jumps over single/double cacti. Starts learning when to crouch. |
| 🦅 **Sky Sweeper** | `600 - 1000` | Reacts to high speeds and handles low-flying birds and complex groupings. |
| 👑 **Dino God** | `1000+` | Master class. Plays indefinitely, failing only to edge cases at terminal speed. |

---

## 📊 Neural Network Inputs & Rewards

### State Vector (8-10 Normalized Dimensions)
The network consumes a normalized vector of features representing the immediate environment:

| Index | Feature | Description | Normalization |
| :---: | :--- | :--- | :--- |
| **0** | `dist_to_next` | Distance to oncoming obstacle | $\text{Distance} \div \text{Canvas Width}$ |
| **1** | `obs_width` | Obstacle width | $\text{Width} \div 80$ |
| **2** | `obs_height` | Obstacle height | $\text{Height} \div \text{Ground } Y$ |
| **3** | `obs_type` | Obstacle classification | $0.0 = \text{Cactus}, 1.0 = \text{Bird}$ |
| **4** | `bird_height` | Flight height (birds only) | $\text{Altitude} \div \text{Ground } Y$ |
| **5** | `speed` | Speed of game | $\text{Speed} \div 22.0$ |
| **6** | `dino_y` | Dino altitude above ground | $\text{Height} \div \text{Ground } Y$ |
| **7** | `is_crouching` | Crouch state indicator | $1.0 = \text{Yes}, 0.0 = \text{No}$ |
| **8** *(AG)* | `gravity_dir` | Active gravity direction | $1.0 = \text{Normal}, 0.0 = \text{Inverted}$ |
| **9** *(AG)* | `time_since_flip` | Time elapsed since last flip | $\min(\text{Frames}, 300) \div 300$ |

### Reward Structure
*   **Step Survival**: `+0.1` reward per frame survived.
*   **Obstacle Cleared**: `+5.0` reward for successfully crossing an obstacle.
*   **Collision**: `-10.0` penalty (immediate game over).
*   **Gravity Flip Survival (Antigravity Only)**: `+0.05` bonus per frame for the first 60 frames after a flip.

---

## 🎛️ Training Hyperparameters

The default hyperparameters are pre-tuned for stable and fast convergence:

*   **Learning Rate ($\alpha$)**: `1e-3` (Optimizer: Adam)
*   **Discount Factor ($\gamma$)**: `0.99` (High priority on long-term survival)
*   **Exploration Rate ($\epsilon$)**: Starts at `1.0`, decays by `0.995` per episode, minimum `0.01`
*   **Batch Size**: `64`
*   **Replay Buffer Capacity**: `50,000` transitions
*   **Target Network Sync**: Every `1,000` steps

---

## 🛠️ Troubleshooting

#### 🔴 `ChromeDriver not found` or Version Mismatch
The project uses `webdriver-manager` to automatically download the correct ChromeDriver. If you encounter issues, run:
```bash
pip install --upgrade webdriver-manager
```
Also, ensure Google Chrome is updated to the latest version.

#### 🔴 Training runs slowly
To maximize training speed, use the `--headless` flag. This disables browser rendering and Selenium UI synchronization:
```bash
python main.py train --headless
```

#### 🔴 `import torch` fails
If PyTorch is not configured for your environment, install the CPU-optimized wheel:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

*Made with ❤️ using Deep Q-Learning, PyTorch, and Selenium.*
