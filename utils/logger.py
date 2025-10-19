import csv
import os

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
CSV_FILE = os.path.join(LOG_DIR, "training_log.csv")

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "total_reward", "steps"])

def log_episode(ep: int, reward: float, steps: int = 0):
    """Logs episode info to both console and CSV."""
    print(f"[Episode {ep}] total_reward={reward:.2f}, steps={steps}")

    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([ep, reward, steps])