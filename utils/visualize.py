import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

def plot_losses(losses, save_path=None):
    """
    Plots policy, value, and total loss..
    Args:
        losses: list of (policy_loss, value_loss, total_loss)
        save_path: if given, saves figure to file
    """
    policy_losses, value_losses, total_losses = zip(*losses)
    plt.figure(figsize=(8, 5))
    # plt.plot(policy_losses, label="Policy Loss")
    # plt.plot(value_losses, label="Value Loss")
    plt.plot(total_losses, label="Total Loss")
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_gantt(resources, tasks, title="Task Assignment Gantt Chart"):
    """
    resources: list of resources objects with busy intervals
    tasks: list of task objects with start/end times
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = list(mcolors.TABLEAU_COLORS.values())

    for t in tasks:
        if t.started and t.resource_id >= 0:
            r_idx = t.resource_id
            start = t.start_time
            end = t.finish_time
            color = colors[t.id % len(colors)]
            ax.barh(r_idx, end - start, left=start, height=0.5, color=color, edgecolor='black', alpha=0.7)
            ax.text(start + 0.1, r_idx, f"T{t.id}", va="center", ha="left", fontsize=8, color='black')

    ax.set_yticks(range(len(resources)))
    ax.set_yticklabels([f"R{r.id}" for r in resources])
    ax.set_xlabel("Time")
    ax.set_ylabel("Resources")
    ax.set_title(title)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)