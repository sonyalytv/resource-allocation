from dataclasses import dataclass

@dataclass
class Task:
    """Represents a single one-time task."""
    id: int
    arrival: int
    duration: int
    reward: float
    deadline: int

    started: bool = False
    finished: bool = False
    start_time: int = -1
    finish_time: int = -1
    resource_id: int = -1

    def is_available(self, current_time: int) -> bool:
        """
        Checks if the task can be started at current_time.
        Conditions:
        - has arrived
        - not yet started
        - not finished
        """

        return (
            (self.arrival <= current_time)
            and (not self.started)
            and (not self.finished)
        )
    
    def can_meet_deadline(self, current_time: int) -> bool:
        """
        Checks if the task can be finihed before its deadline
        if started at current_time.
        """

        return (current_time + self.duration) <= self.deadline
    
    def start(self, current_time: int, resource_id: int = -1):
        """Mark the task as started."""
        self.started = True
        self.start_time = current_time
        self.finish_time = current_time + self.duration
        self.resource_id = resource_id

    def finish(self):
        """Mark the task as completed."""
        self.finished = True
