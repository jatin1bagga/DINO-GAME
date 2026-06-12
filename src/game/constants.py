"""
constants.py
============
Central configuration file for the AI Dinosaur Game.
All magic numbers and tunable parameters live here so that
the rest of the codebase is self-documenting and easy to adjust.
"""

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
SCREEN_WIDTH: int = 1200
SCREEN_HEIGHT: int = 400
FPS: int = 60
WINDOW_TITLE: str = "AI Dino Game — Deep Q-Learning"

# ---------------------------------------------------------------------------
# Colours  (R, G, B)
# ---------------------------------------------------------------------------
COL_BG           = (247, 247, 247)   # Off-white background
COL_GROUND       = (83,  83,  83)    # Dark-grey ground strip
COL_DINO         = (83,  83,  83)    # Dinosaur body
COL_DINO_EYE     = (247, 247, 247)   # Eye highlight
COL_CACTUS       = (83,  83,  83)    # Cactus
COL_BIRD         = (83,  83,  83)    # Bird (pterodactyl)
COL_CLOUD        = (200, 200, 200)   # Cloud
COL_SCORE        = (83,  83,  83)    # Score text
COL_HUD_BG       = (30,  30,  40, 200)  # Semi-transparent HUD panel
COL_HUD_TEXT     = (220, 220, 255)   # HUD text
COL_HUD_ACCENT   = (100, 200, 255)   # HUD accent / highlight
COL_HUD_ACTION   = {
    0: (180, 180, 180),   # Do Nothing — grey
    1: (100, 255, 150),   # Jump — green
    2: (255, 200, 80),    # Crouch — amber
}
COL_GRAPH_LINE   = (60,  120, 255)
COL_GRAPH_AVG    = (255, 100, 80)

# ---------------------------------------------------------------------------
# Ground / World
# ---------------------------------------------------------------------------
GROUND_Y: int = 320          # Y-coordinate of the top of the ground strip
GROUND_THICKNESS: int = 4    # Pixel height of the ground line

# ---------------------------------------------------------------------------
# Game speed
# ---------------------------------------------------------------------------
INITIAL_SPEED: float = 6.0       # Starting horizontal scroll speed (px/frame)
MAX_SPEED: float     = 22.0      # Hard cap on scroll speed
SPEED_INCREMENT: float = 0.002   # Speed added each frame (gradual acceleration)

# ---------------------------------------------------------------------------
# Dinosaur geometry & physics
# ---------------------------------------------------------------------------
DINO_X: int           = 100      # Fixed horizontal position of the dinosaur
DINO_WIDTH: int       = 44       # Standing width in pixels
DINO_HEIGHT: int      = 47       # Standing height in pixels
DINO_CROUCH_WIDTH: int  = 58     # Crouching width (wider)
DINO_CROUCH_HEIGHT: int = 26     # Crouching height in pixels

GRAVITY: float        = 0.85     # Downward acceleration (px/frame²)
JUMP_VELOCITY: float  = -16.0    # Initial upward velocity on jump (negative = up)
DOUBLE_JUMP: bool     = False     # Allow double-jump (set True to enable)

# ---------------------------------------------------------------------------
# Obstacles
# ---------------------------------------------------------------------------
# Minimum and maximum horizontal gap between consecutive obstacles (px)
MIN_OBSTACLE_GAP: int = 700
MAX_OBSTACLE_GAP: int = 1400

# Cactus variants: (width, height) tuples
CACTUS_VARIANTS: list = [
    (17, 35),   # Small single
    (25, 50),   # Medium single
    (49, 50),   # Double cactus
    (73, 50),   # Triple cactus
    (17, 70),   # Tall single
]

# Bird (pterodactyl) flight heights — distance above ground
BIRD_HEIGHTS: list = [
    20,    # Low — must jump to avoid (or jump+crouch)
    80,    # Mid — must jump or crouch
    140,   # High — must crouch only
]
BIRD_WIDTH: int  = 46
BIRD_HEIGHT: int = 30
BIRD_FLAP_INTERVAL: int = 15   # Frames between wing-flap animation frames

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
SCORE_PER_FRAME: float = 0.1       # Points earned each frame alive
SCORE_MILESTONE: int   = 100       # Every N points → brief speed boost feedback

# ---------------------------------------------------------------------------
# AI / RL constants (used in game_env for normalisation)
# ---------------------------------------------------------------------------
# These are the normalisation denominators for the state vector
NORM_DISTANCE: float = float(SCREEN_WIDTH)
NORM_WIDTH: float    = 80.0
NORM_HEIGHT: float   = float(GROUND_Y)
NORM_SPEED: float    = MAX_SPEED

# Reward shaping
REWARD_SURVIVE: float   =  0.1    # Per frame alive
REWARD_CLEAR: float     =  5.0    # Successfully passed an obstacle
REWARD_COLLISION: float = -10.0   # Hit an obstacle

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
ACTION_NOTHING: int = 0
ACTION_JUMP: int    = 1
ACTION_CROUCH: int  = 2
NUM_ACTIONS: int    = 3

# ---------------------------------------------------------------------------
# State vector size
# ---------------------------------------------------------------------------
STATE_SIZE: int = 8
# [dist, obs_w, obs_h, obs_type, bird_h, speed, dino_y, dino_crouching]

# ---------------------------------------------------------------------------
# Training defaults (overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULT_EPISODES: int  = 2000
DEFAULT_HEADLESS: bool = False     # Show pygame window during training
CHECKPOINT_INTERVAL: int = 50      # Save checkpoint every N episodes
LOG_INTERVAL: int        = 10      # Print stats every N episodes

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_DIR: str      = "models"
CHECKPOINT_DIR: str = "models/checkpoints"
LOG_DIR: str        = "logs"
GRAPH_DIR: str      = "graphs"
BEST_MODEL_PATH: str = "models/best_model.pth"
LOG_PATH: str        = "logs/training_stats.csv"
GRAPH_PATH: str      = "graphs/performance.png"
