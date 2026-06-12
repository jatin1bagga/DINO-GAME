# 🦕 AI Dinosaur Game — Self-Learning Agent (Deep Q-Learning)

A Python project where an AI agent learns to play a faithful replica of the Chrome Dinosaur game from scratch using **Deep Q-Learning (DQN)** with PyTorch. The AI controls the game through Selenium by driving a local HTML replica that exposes game state via JavaScript.

---

## How It Works

```
Chrome Browser (game.html)          Python (DQN Agent)
─────────────────────────           ──────────────────
  window.resetGame()         ←──     env.reset()
  window.stepGame(action, n) ←──     env.step(action)
  window.GAME_STATE          ──→     state vector (8 floats)
                                     ↓
                                  DQN Neural Net
                                     ↓
                                  Q(s,0), Q(s,1), Q(s,2)
                                     ↓
                                  argmax → action
```

The agent learns through **Double DQN** with:
- **Experience Replay** (50k buffer) — breaks correlation between samples
- **Target Network** — stabilises training targets
- **Dueling Architecture** — separates state value from action advantage
- **Epsilon-greedy** exploration that decays from 1.0 → 0.01

---

## Project Structure

```
DINO GAME/
├── game.html                  ← Chrome Dino replica (open in browser)
├── antigravity.html           ← Antigravity variant
├── main.py                    ← Entry point (CLI)
├── requirements.txt
├── setup_venv.bat             ← Windows one-click setup
│
├── src/
│   ├── env/
│   │   └── chrome_env.py      ← Selenium ↔ game bridge
│   ├── ai/
│   │   ├── neural_network.py  ← DQN / DuelingDQN (PyTorch)
│   │   ├── replay_buffer.py   ← Experience replay memory
│   │   └── dqn_agent.py       ← Full DQN agent
│   ├── training/
│   │   ├── trainer.py         ← Training loop + checkpointing
│   │   └── plotter.py         ← Live + static performance graphs
│   └── antigravity/
│       └── antigravity_env.py ← Extended env for gravity-flip game
│
├── models/
│   ├── best_model.pth         ← Best model (auto-saved)
│   ├── final_model.pth        ← Final model after training
│   └── checkpoints/           ← Periodic saves (every 50 episodes)
├── logs/
│   └── training_stats.csv     ← Per-episode stats log
└── graphs/
    └── performance.png        ← Training performance chart
```

---

## Setup

### Requirements
- **Python 3.9+**
- **Google Chrome** (any recent version)
- Internet connection (for the first run only — to download ChromeDriver automatically)

### Step 1 — Virtual Environment (Windows)

**Option A — Double-click setup script:**
```
setup_venv.bat
```

**Option B — Manual:**
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Verify
```bash
python -c "import torch, selenium, matplotlib; print('All OK')"
```

---

## Running

### Train the AI (recommended first step)
```bash
# Activate venv first
venv\Scripts\activate

# Train with visible browser (watch it learn!)
python main.py train

# Train faster without browser window
python main.py train --headless

# Train for more episodes
python main.py train --episodes 5000

# Resume from a saved checkpoint
python main.py train --resume models/best_model.pth
```

### Watch the trained AI play
```bash
python main.py watch
python main.py watch --model models/checkpoints/ep_00500.pth --episodes 10
```

### Play yourself (human mode)
```bash
python main.py play
```
Controls: `SPACE` / `↑` = Jump, `↓` = Crouch

### Antigravity Mode
```bash
# Train antigravity AI
python main.py antigravity

# Watch antigravity AI
python main.py antigravity --watch
```

---

## All CLI Options

```
python main.py train [options]
  --episodes N        Number of training episodes (default: 2000)
  --headless          No browser window (faster)
  --resume PATH       Resume from checkpoint
  --frames N          Game frames per agent step (default: 4)
  --no-plot           Disable live matplotlib graph
  --lr FLOAT          Learning rate (default: 0.001)
  --gamma FLOAT       Discount factor (default: 0.99)
  --epsilon-decay F   Epsilon decay per episode (default: 0.995)
  --batch-size N      Mini-batch size (default: 64)
  --buffer N          Replay buffer size (default: 50000)

python main.py watch [options]
  --model PATH        Path to .pth checkpoint (default: models/best_model.pth)
  --episodes N        How many games to watch (default: 5)

python main.py antigravity [options]
  --watch             Watch instead of training
  --model PATH        Antigravity model path
  --episodes N        (default: 2000)
  --headless
  --resume PATH
```

---

## State Vector (8 features fed to the neural network)

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | `dist_to_next` | Distance to next obstacle ÷ screen width |
| 1 | `obs_width` | Obstacle width ÷ 80 |
| 2 | `obs_height` | Obstacle height ÷ ground_y |
| 3 | `obs_type` | 0 = cactus, 1 = bird |
| 4 | `bird_height` | Bird flight height ÷ ground_y (0 for cacti) |
| 5 | `speed` | Current game speed ÷ 22 (max) |
| 6 | `dino_y` | Dino air height ÷ ground_y (0 = on ground) |
| 7 | `is_crouching` | 1 if crouching, else 0 |

**Antigravity adds 2 more:**
| 8 | `gravity_dir` | 1.0 = normal, 0.0 = inverted |
| 9 | `time_since_flip` | Frames since last flip ÷ 300 |

---

## Reward Function

| Event | Reward |
|-------|--------|
| Survive one step | +0.1 |
| Clear an obstacle | +5.0 |
| Collision (game over) | −10.0 |
| Antigravity: survive 60 frames after flip | +0.05 bonus |

---

## Learning Curve

| Episodes | Expected Behaviour |
|----------|-------------------|
| 0–100 | Random, dies instantly |
| 100–300 | Starts jumping occasionally |
| 300–600 | Reliably jumps over cacti |
| 600–1000 | Handles birds and high-speed cacti |
| 1000+ | Near-perfect play; only rare birds cause failures |

---

## Antigravity Mode — Design Notes

The Antigravity variant changes the AI's challenge significantly:

- **Action 1** = `FLIP GRAVITY` (not jump). The dino flips between running on the floor and the ceiling.
- **Obstacles** spawn on both floor and ceiling, with bias toward the current gravity surface.
- **Extended state** (10-dim) includes gravity direction and time since last flip, so the agent can learn timing patterns.
- **Reward shaping** gives a small bonus for surviving the first 60 frames after a gravity flip (the most dangerous window).

The same DQN architecture works — only the state size (8→10) and action semantics change.

---

## Troubleshooting

### "ChromeDriver not found"
```bash
pip install webdriver-manager
# webdriver-manager auto-downloads the correct ChromeDriver version
```

### "Chrome not found" / browser doesn't open
- Make sure Google Chrome is installed
- Try: `where chrome` in cmd — if not found, install Chrome from google.com/chrome

### Training is very slow
```bash
python main.py train --headless --frames 6
# --headless removes rendering overhead
# --frames 6 skips more frames per decision (less frequent updates)
```

### Game crashes mid-training
The trainer automatically detects browser errors and saves a checkpoint. Resume with:
```bash
python main.py train --resume models/best_model.pth
```

### `import torch` fails
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Live plot not showing
```bash
pip install matplotlib
# On some systems, change backend in plotter.py: matplotlib.use("Qt5Agg")
```

---

## Performance Evaluation

After training, evaluate the model objectively:
```bash
python main.py watch --episodes 20
```
This runs 20 episodes with **no exploration** (ε=0) and reports:
- Score per episode
- Average score
- Best score

A well-trained agent should achieve average scores of **500–1500** within 1000 training episodes.

---

## Model Checkpoints

| File | Saved when |
|------|-----------|
| `models/best_model.pth` | New high score is reached |
| `models/final_model.pth` | Training ends (any reason) |
| `models/checkpoints/ep_NNNNN.pth` | Every 50 episodes |

Each checkpoint contains: network weights, optimizer state, epsilon, step count, episode count. Training can be resumed from any checkpoint.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | DQN neural network (forward pass + training) |
| `numpy` | State vector operations |
| `selenium` | Controls Chrome browser |
| `webdriver-manager` | Auto-downloads ChromeDriver |
| `matplotlib` | Training graphs |

---

*Built with ❤️ using Deep Q-Learning (DQN) + PyTorch + Selenium*
