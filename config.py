import torch

class Config:
    """Configuration parameters for resource allocation environment."""

    # Environment
    R_RESOURCES: int = 5
    N_TASKS: int = 20
    MAX_TIME: int = 100
    MAX_ARRIVAL: int = 80
    MAX_DURATION: int = 20
    MAX_REWARD: float = 20.0
    TASK_FEATURES: int = 6

    # RL + MCTS
    ACTION_DIM: int = R_RESOURCES * N_TASKS + 1
    STATE_DIM: int = 1 + R_RESOURCES + N_TASKS * TASK_FEATURES
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    C_PUCT = 1.0
    MCTS_SIMULATIONS = 50

    # Training
    TRAIN_EPISODES = 1000
    TRAIN_PERIOD = 10
    BATCH_SIZE = 64
    EPOCHS = 5
    LR = 1e-4
    REPLAY_SIZE = 5000

    PLOT_PERIOD = 1