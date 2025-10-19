import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PolicyValueNet(nn.Module):
    """
    Neural network that predicts policy (action probabilities) and value (expected return).
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        Args:
            x (torch.tensor or np.ndarray): input state, shape [batch_size, state_dim] or [state_dim]
        Returns:
            policy (tensor): raw action scores, shape [batch_size, action_dim]
            value (tensor): predicted scalar value, shape [batch_size, 1]
        """
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)

        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))

        policy = self.policy_head(h)
        value = torch.tanh(self.value_head(h))

        return policy, value
    