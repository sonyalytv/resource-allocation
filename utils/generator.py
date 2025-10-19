import numpy as np
import random
from env.task import Task

def generate_tasks(cfg):
    """
    Generates a list of random tasks given config.
    """
    tasks = []
    n = random.randint(1, cfg.N_TASKS)
    for i in range(n):
        arrival = random.randint(0, cfg.MAX_ARRIVAL)
        duration = random.randint(1, cfg.MAX_DURATION)
        reward = round(random.uniform(1, cfg.MAX_REWARD), 2)
        deadline = arrival + duration + random.randint(0, cfg.MAX_TIME - arrival - duration)
        tasks.append(Task(i, arrival, duration, reward, deadline))
    return tasks
    
