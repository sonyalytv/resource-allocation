import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class ReplayBuffer:
    """Stores state, policy, and return triples for training."""

    def __init__(self, max_size=10000, action_dim=None, env=None):
        self.max_size = max_size
        self.buffer = []
        self.action_dim = action_dim
        self.env = env

    def add(self, state, pi, value):
        """
        Add a single training example.

        Args:
            state: np.array, environment state
            pi: dict {action: probability} from MCTS
            value: float, estimated return from MCTS
        """
        if value is None:
            value = 0.0

        # Convert pi dict to vector matching action_dim
        if isinstance(pi, dict):
            action_dim = self.action_dim if self.env is not None else len(pi)
            pi_vec = torch.zeros(action_dim, dtype=torch.float32)

            for action, prob in pi.items():
                if self.env is not None:
                    idx = self.env.tuple_to_action(action)
                else:
                    idx = action if isinstance(action, int) else (action_dim - 1)
                pi_vec[idx] = prob
        else:
            pi_vec = torch.tensor(pi, dtype=torch.float32)

        # Store as tuple
        self.buffer.append((state, pi_vec, float(value)))

        # Keep buffer within max size
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)

    def as_tensors(self):
        """
        Returns:
            states: torch.FloatTensor [batch_size, state_dim]
            pis: torch.FloatTensor [batch_size, action_dim]
            values: torch.FloatTensor [batch_size, 1]
        """
        states = torch.tensor(np.array([s for s, _, _ in self.buffer], dtype=np.float32))
        pis = torch.stack([p for _, p, _ in self.buffer], dim=0)
        values = torch.tensor([v for _, _, v in self.buffer], dtype=torch.float32).unsqueeze(1)
        return states, pis, values


def train(network, replay_buffer, lr=1e-3, batch_size=32, epochs=1):
    """
    Train PolicyValueNet on data from the replay buffer.

    Args:
        network: PolicyValueNet
        replay_buffer: ReplayBuffer
        lr: learning rate
        batch_size: int
        epochs: number of passes over buffer
    """
    optimizer = optim.Adam(network.parameters(), lr=lr)
    mse_loss = nn.MSELoss()

    # Get tensors
    states, target_pis, target_values = replay_buffer.as_tensors()
    dataset_size = states.size(0)

    total_loss = 0.0
    batches = 0
    losses = []

    for epoch in range(epochs):
        permutation = torch.randperm(dataset_size)
        for i in range(0, dataset_size, batch_size):
            idx = permutation[i:i+batch_size]
            batch_states = states[idx]
            batch_target_pis = target_pis[idx]
            batch_target_values = target_values[idx]

            # Forward pass
            pred_policy, pred_values = network(batch_states)

            # Policy loss: pi^T * log p
            log_probs = F.log_softmax(pred_policy, dim=1)
            policy_loss = (batch_target_pis * log_probs).sum(dim=1).mean()

            # Value loss: (z - v)^2
            value_loss = F.mse_loss(pred_values.squeeze(-1), batch_target_values.squeeze(-1))

            loss = policy_loss + value_loss

            # Backpropagate
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            losses.append((policy_loss.item(), value_loss.item(), loss.item()))

    return losses