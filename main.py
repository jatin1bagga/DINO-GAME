"""
main.py
=======
Entry point for the AI Dinosaur Game project.

Usage
-----
    # Train from scratch (browser window visible)
    python main.py train

    # Train headless (faster, no window)
    python main.py train --headless --episodes 3000

    # Resume training from last checkpoint
    python main.py train --resume models/best_model.pth

    # Watch the best trained model play
    python main.py watch

    # Watch a specific checkpoint
    python main.py watch --model models/checkpoints/ep_00500.pth

    # Train the Antigravity variant
    python main.py antigravity

    # Watch Antigravity model
    python main.py antigravity --watch

    # Human play mode (no AI — just opens the game in browser)
    python main.py play
"""

import os
import sys
import argparse
import logging

# ── Ensure project root is on the path ────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ──────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="AI Dinosaur Game — Deep Q-Learning Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", help="sub-command")

    # ── train ─────────────────────────────────────────────────────
    train_p = sub.add_parser("train", help="Train the DQN agent")
    train_p.add_argument("--episodes",      type=int,   default=2000,
                         help="Number of training episodes (default 2000)")
    train_p.add_argument("--headless",      action="store_true",
                         help="Run Chrome without a visible window (faster)")
    train_p.add_argument("--resume",        type=str,   default=None,
                         help="Path to checkpoint to resume from")
    train_p.add_argument("--frames",        type=int,   default=4,
                         help="Game frames advanced per agent step (default 4)")
    train_p.add_argument("--no-plot",       action="store_true",
                         help="Disable real-time matplotlib graph")
    train_p.add_argument("--lr",            type=float, default=1e-3)
    train_p.add_argument("--gamma",         type=float, default=0.99)
    train_p.add_argument("--epsilon-decay", type=float, default=0.995)
    train_p.add_argument("--batch-size",    type=int,   default=64)
    train_p.add_argument("--buffer",        type=int,   default=50_000)
    train_p.add_argument("--game",          type=str,   default="game.html",
                         help="Path to game HTML file")

    # ── watch ─────────────────────────────────────────────────────
    watch_p = sub.add_parser("watch", help="Watch a trained model play")
    watch_p.add_argument("--model",    type=str, default="models/best_model.pth",
                         help="Path to model checkpoint (.pth)")
    watch_p.add_argument("--episodes", type=int, default=5,
                         help="Number of games to watch (default 5)")
    watch_p.add_argument("--frames",   type=int, default=4)
    watch_p.add_argument("--game",     type=str, default="game.html")

    # ── antigravity ───────────────────────────────────────────────
    ag_p = sub.add_parser("antigravity", help="Train / watch Antigravity mode")
    ag_p.add_argument("--watch",    action="store_true",
                      help="Watch instead of training")
    ag_p.add_argument("--model",    type=str,
                      default="models/antigravity/best_antigravity.pth")
    ag_p.add_argument("--episodes", type=int,   default=2000)
    ag_p.add_argument("--headless", action="store_true")
    ag_p.add_argument("--resume",   type=str,   default=None)
    ag_p.add_argument("--frames",   type=int,   default=4)
    ag_p.add_argument("--game",     type=str,   default="antigravity.html")

    # ── play (human mode) ─────────────────────────────────────────
    play_p = sub.add_parser("play", help="Open the game for human play")
    play_p.add_argument("--antigravity", action="store_true",
                        help="Open the Antigravity variant")

    return parser


# ──────────────────────────────────────────────────────────────────────────
# Sub-command handlers
# ──────────────────────────────────────────────────────────────────────────

def cmd_train(args) -> None:
    """Train the standard DQN agent."""
    from src.training.trainer import Trainer

    print_banner("TRAINING MODE", args.game)

    trainer = Trainer(
        html_path        = args.game,
        n_episodes       = args.episodes,
        headless         = args.headless,
        frames_per_step  = args.frames,
        resume_from      = args.resume,
        live_plot        = not args.no_plot,
        lr               = args.lr,
        gamma            = args.gamma,
        epsilon_decay    = args.epsilon_decay,
        batch_size       = args.batch_size,
        buffer_capacity  = args.buffer,
    )
    trainer.train()


def cmd_watch(args) -> None:
    """Watch a trained model play."""
    from src.training.trainer import Trainer

    print_banner("WATCH MODE", args.game)

    # Trainer in watch-only mode (no training parameters matter)
    trainer = Trainer(html_path=args.game, n_episodes=0, frames_per_step=args.frames)
    trainer.watch(model_path=args.model, n_episodes=args.episodes)


def cmd_antigravity(args) -> None:
    """Train or watch the Antigravity variant."""
    from src.antigravity.antigravity_env import AntigravityEnv, train_antigravity
    from src.ai.dqn_agent import DQNAgent
    from selenium import webdriver

    print_banner("ANTIGRAVITY MODE", args.game)

    if args.watch:
        # Watch mode for Antigravity
        agent = DQNAgent(
            state_size = AntigravityEnv.STATE_SIZE,
            n_actions  = AntigravityEnv.N_ACTIONS,
        )
        if not os.path.exists(args.model):
            print(f"[ERROR] Model not found: {args.model}")
            print("        Train first with:  python main.py antigravity")
            sys.exit(1)
        agent.load(args.model)
        agent.set_eval_mode()

        env = AntigravityEnv(args.game, headless=False, frames_per_step=args.frames)
        print(f"[WATCH] Antigravity model: {args.model}")
        scores = []
        try:
            for ep in range(5):
                state = env.reset()
                done  = False
                while not done:
                    action = agent.select_action(state, training=False)
                    state, _, done, info = env.step(action)
                    env.update_hud(action=action, epsilon=0.0,
                                   episode=ep+1, score=info["score"])
                scores.append(env._episode_score)
                print(f"  Episode {ep+1}: Score = {env._episode_score}")
        finally:
            env.close()
        if scores:
            print(f"  Average: {sum(scores)/len(scores):.1f}")
    else:
        # Train mode
        train_antigravity(
            html_path       = args.game,
            n_episodes      = args.episodes,
            headless        = args.headless,
            frames_per_step = args.frames,
            resume_from     = args.resume,
        )


def cmd_play(args) -> None:
    """Open the game in Chrome for human play (no AI)."""
    import time
    from pathlib import Path
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    game_file = "antigravity.html" if args.antigravity else "game.html"
    html_path = Path(game_file).resolve()

    print_banner("HUMAN PLAY MODE", game_file)
    print("  Use SPACE / ↑ to jump, ↓ to crouch.")
    print("  Close the browser window when done.\n")

    options = Options()
    options.add_argument("--window-size=1300,600")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])

    try:
        from webdriver_manager.chrome import ChromeDriverManager
        from selenium.webdriver.chrome.service import Service
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()), options=options
        )
    except ImportError:
        driver = webdriver.Chrome(options=options)

    driver.get(html_path.as_uri())
    print("  [Browser opened] — press Ctrl+C here to quit.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        driver.quit()


# ──────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────

def print_banner(mode: str, game: str) -> None:
    print("\n" + "━" * 60)
    print(f"  🦕  AI DINO GAME  |  {mode}")
    print(f"      Game : {game}")
    print("━" * 60)


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        format="[%(levelname)s] %(name)s: %(message)s",
        level=level,
    )


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    setup_logging()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "watch":
        cmd_watch(args)
    elif args.command == "antigravity":
        cmd_antigravity(args)
    elif args.command == "play":
        cmd_play(args)
    else:
        parser.print_help()
        print("\n  Quick start:")
        print("    python main.py train           # start training")
        print("    python main.py watch           # watch best model")
        print("    python main.py antigravity     # train antigravity mode")
        print("    python main.py play            # human play\n")


if __name__ == "__main__":
    main()
