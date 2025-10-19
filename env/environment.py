import numpy as np
from env.task import Task
from env.resource import Resource
from utils.generator import generate_tasks

class ResourceAllocationEnv:
    """
    Environment for resource allocation task.
    State: (current time, resources, tasks).
    Action: assign resource -> task or do nothing.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.time = 0
        self.resources = []
        self.tasks = {}
        self.done = False
        self.total_reward = 0

    def reset(self) -> np.ndarray:
        """Resets environment and generates new tasks."""
        self.time = 0
        self.done = False
        self.total_reward = 0

        # Generate tasks
        tasks_list = generate_tasks(self.cfg)
        self.tasks = {t.id: t for t in tasks_list}

        # Create resources
        self.resources = [Resource(id=i) for i in range(self.cfg.R_RESOURCES)]

        return self.encode_state()

    def step(self, action: int) -> tuple:
        """
        Executes an action in the environment.
        Returns: (next_state, reward, done, info)
        action = (resource_id, task_id) or None
        """
        reward = 0

        if action is not None:
            r_id, t_id = action
            resource = self.resources[r_id]
            task = self.tasks[t_id]

            if resource.is_free(self.time) and task.is_available(self.time) and task.can_meet_deadline(self.time):
                task.start(self.time, resource_id=resource.id)
                resource.assign_task(task.id, self.time, task.duration)
                reward += task.reward

        self.time += 1

        # Free resources if their task is done
        for resource in self.resources:
            finished_id = resource.free_if_done(self.time, self.tasks)
            if finished_id is not None:
                # Optional: add reward when completing a task
                pass

        all_finished = all(t.finished or (not t.can_meet_deadline(self.time)) for t in self.tasks.values())
        self.done = all_finished or self.time >= self.cfg.MAX_TIME

        self.total_reward += reward
        state = self.encode_state()
        info = {"time": self.time, "total_reward": self.total_reward}
        # print("Step encode_state length:", len(state))
        return state, reward, self.done, info

    def valid_actions(self) -> list:
        """
        Returns a list of valid actions (r_id, t_id) + None at the current time step.
        """
        actions = []
        for res in self.resources:
            if res.is_free(self.time):
                for task_id, task in self.tasks.items():
                    if task.is_available(self.time) and task.can_meet_deadline(self.time):
                        actions.append((res.id, task_id))
        actions.append(None)  # "do nothing"
        return actions

    def encode_state(self) -> np.ndarray:
        """
        Encodes current environment state into a fixed-size vector.
        (time, resources, tasks)
        """
        # Normalize time by MAX_TIME
        time_feat = np.array([self.time / self.cfg.MAX_TIME], dtype=np.float32)

        # Resources: normalize busy_until
        res_feat = [r.busy_until / self.cfg.MAX_TIME for r in self.resources]

        # Tasks: flatten (arrival, duration, reward, deadline, started, finished)
        task_feat = []
        tasks = list(self.tasks.values())[:self.cfg.N_TASKS]
        for t in tasks:
            task_feat.extend([
                t.arrival / self.cfg.MAX_TIME,
                t.duration / self.cfg.MAX_TIME,
                t.reward / self.cfg.MAX_REWARD,
                t.deadline / self.cfg.MAX_TIME,
                float(t.started),
                float(t.finished),
            ])

        while len(tasks) < self.cfg.N_TASKS:
            task_feat.extend([0.0] * self.cfg.TASK_FEATURES)
            tasks.append(None)
        
        state_vector = np.concatenate([time_feat, res_feat, task_feat]).astype(np.float32)
        return state_vector

    def action_space(self):
        """Return all possible actions (tuples + None)."""
        actions = [(r, t) for r in range(self.cfg.R_RESOURCES) for t in range(self.cfg.N_TASKS)]
        actions.append(None)
        return actions
    
    def tuple_to_action(self, action_tuple):
        """Convert (resource, task) tuple or None to flat index."""
        all_actions = self.action_space()
        return all_actions.index(action_tuple)
    
    def action_to_tuple(self, action_idx):
        """Convert flat index back to (resource, task) tuple or None."""
        all_actions = self.action_space()
        return all_actions[action_idx]