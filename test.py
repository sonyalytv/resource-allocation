import torch
from config import Config
from env.environment import ResourceAllocationEnv
from agent.rl_model import PolicyValueNet
from agent.mcts import MCTS
from agent.policy_wrapper import PolicyValueWrapper
from utils.visualize import plot_gantt

def demo_run(episodes=5):
    cfg = Config()
    env = ResourceAllocationEnv(cfg)
    net = PolicyValueNet(cfg.STATE_DIM, cfg.ACTION_DIM).to(cfg.DEVICE)
    policy_fn = PolicyValueWrapper(net, env, device=cfg.DEVICE)

    for ep in range(episodes):
        state = env.reset()
        done = False
        step_count = 0
        print(f"\n--- Episode {ep+1} ---")

        while not done:
            # Run MCTS to select action
            mcts = MCTS(env, policy_fn, c_puct=cfg.C_PUCT, num_simulations=cfg.MCTS_SIMULATIONS)
            action = mcts.run(state)

            # Step environment
            next_state, reward, done, info = env.step(action)
            step_count += 1
            state = next_state

        print(f"Episode {ep+1} finished in {step_count} steps, total_reward={info['total_reward']:.2f}")
        # Visualize Gantt chart
        plot_gantt(env.resources, list(env.tasks.values()), title=f"Episode {ep+1} Gantt Chart")

if __name__ == "__main__":
    demo_run()
