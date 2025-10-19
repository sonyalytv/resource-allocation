import torch
import torch.nn.functional as F
import numpy as np

class PolicyValueWrapper:
    def __init__(self, net, env, device="cpu"):
        """
        net: instance of PolicyValueNet
        env: environment object (to query valid actions)
        """
        self.net = net
        self.env = env
        self.device = device

    def __call__(self, state):
        """
        Args:
            state: np.array of shape [state_dim]
        Returns:
            action_probs: dict {action tuple: probability}
            value: scalar
        """
        state = np.asarray(state, dtype=np.float32)
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        # print("Wrapper got state shape:", state_tensor.shape)
        policy, value = self.net(state_tensor)
        policy = policy.squeeze(0)
        value = value.item()

        valid_actions = self.env.valid_actions()
        action_space = self.env.action_space()
        mask = torch.full_like(policy, float("-inf"))
        
        for a in valid_actions:
            idx = self.env.tuple_to_action(a)
            mask[idx] = policy[idx]

        probs = F.softmax(mask, dim=0)

        action_probs = {
            self.env.action_to_tuple(i): probs[i].item()
            for i in range(len(action_space))
            if mask[i] != float("-inf")
        }

        if len(action_probs) == 0:
            action_probs = {None: 1.0}

        return action_probs, value