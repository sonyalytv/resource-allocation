from dataclasses import dataclass

@dataclass
class Resource:
    """Represents a single homogeneous resource (e.g., server)."""
    id: int
    busy_until: int = 0
    current_task: int = -1

    def is_free(self, current_time: int) -> bool:
        """Checks if this resource is free at current_time."""
        return self.busy_until <= current_time
    
    def assign_task(self, task_id: int, current_time: int, duration: int):
        """Assigns a task to the resource."""
        self.current_task = task_id
        self.busy_until = current_time + duration

    def free(self):
        """Frees the resource when the task completes."""
        self.current_task = -1

    def free_if_done(self, current_time: int, tasks: dict):
        """
        Free the resource if its task is finished.
        Updates both resource and task states.
        - tasks: dict[int, Task] for lookup
        """
        if self.current_task == -1:
            return None
        
        if current_time >= self.busy_until:
            task = tasks[self.current_task]
            task.finish()
            finished_task = self.current_task
            self.free()
            return finished_task
        
        return None
    