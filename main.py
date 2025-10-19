import numpy as np
import torch
import os
import argparse
from config import Config
from env.environment import ResourceAllocationEnv
from agent.rl_model import PolicyValueNet
from agent.mcts import MCTS
from agent.train import ReplayBuffer, train
from agent.policy_wrapper import PolicyValueWrapper
from utils.logger import log_episode
from utils.visualize import plot_gantt, plot_losses

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def save_checkpoint(network, optimizer, episode, filename="checkpoint.pth"):
    path = os.path.join(CHECKPOINT_DIR, filename)
    torch.save({
        "episode": episode,
        "model_state_dict": network.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)
    print(f"Saved checkpoint at episode {episode} -> {path}")

def load_checkpoint(network, optimizer, filename="checkpoint.pth"):
    path = os.path.join(CHECKPOINT_DIR, filename)
    if os.path.exists(path):
        checkpoint = torch.load(path)
        network.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Loaded checkpoint from {path}, resuming at episode {checkpoint["episode"]}")
        return checkpoint["episode"]
    return 0


def evaluate(net, cfg, episodes=5, use_mcts=True):
    """
    Run evaluation episodes with the trained model.
    """
    net.eval()
    for ep in range(0, episodes):
        env = ResourceAllocationEnv(cfg)
        state = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        policy_fn = PolicyValueWrapper(net, env, device=cfg.DEVICE)

        while not done:
            if use_mcts:
                mcts = MCTS(env, policy_fn, c_puct=cfg.C_PUCT, num_simulations=cfg.MCTS_SIMULATIONS)
                action, _ = mcts.run(state)
            else:
                action_probs, _ = policy_fn(state)
                action = max(action_probs, key=action_probs.get)
            
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            state = next_state
            steps += 1

        print(f"[Eval episode {ep}] total_reward={total_reward:.2f}, steps={steps}")
        plot_gantt(env.resources, list(env.tasks.values()))


def main(verbose=True):
    cfg = Config()
    env = ResourceAllocationEnv(cfg)
    net = PolicyValueNet(cfg.STATE_DIM, cfg.ACTION_DIM).to(cfg.DEVICE)
    replay = ReplayBuffer(max_size=cfg.REPLAY_SIZE, action_dim=cfg.ACTION_DIM, env=env)
    policy_fn = PolicyValueWrapper(net, env, device=cfg.DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.LR)

    for ep in range(cfg.TRAIN_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0.0
        episode_data = []

        while not done:
            # Run MCTS to get improved policy
            mcts = MCTS(env, policy_fn, c_puct=cfg.C_PUCT, num_simulations=cfg.MCTS_SIMULATIONS)
            action, value = mcts.run(state)

            action_probs, _ = policy_fn(state)

            next_state, reward, done, info = env.step(action)
            total_reward += reward

            # Store state, action_probs, empty value
            episode_data.append((state, action_probs, None))
            state = next_state

        # Assign total return to all states
        for s, pi, z in episode_data:
            replay.add(s, pi, z)

        # Log episode
        log_episode(ep, total_reward, steps=len(episode_data))

        if verbose and (ep + 1) % cfg.PLOT_PERIOD == 0:
            plot_gantt(env.resources, list(env.tasks.values()), title=f"Episode {ep}")

        # Periodic training
        if (ep + 1) % cfg.TRAIN_PERIOD == 0:
            losses = train(network=net, replay_buffer=replay, lr=cfg.LR, 
                  batch_size=cfg.BATCH_SIZE, epochs=cfg.EPOCHS)
            print(f"Trained on replay buffer (size: {len(replay.buffer)})\n")
            plot_losses(losses, save_path=f"logs/images/loss_ep_{ep}.png")
            save_checkpoint(net, optimizer, ep, filename="checkpoint.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="Run evaluation using a checkpoint")
    args = parser.parse_args()

    if args.eval:
        cfg = Config()
        net = PolicyValueNet(cfg.STATE_DIM, cfg.ACTION_DIM).to(cfg.DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.LR)
        load_checkpoint(net, optimizer, filename="checkpoint.pth")
        evaluate(net, cfg, episodes=5, use_mcts=True)
    else:
        main()