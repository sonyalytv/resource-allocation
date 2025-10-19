import numpy as np
import math
import random
from collections import defaultdict
import copy

class MCTSNode:
    """
    Represents a node in the MCTS search tree.
    """
    def __init__(self, state, parent=None):
        self.state = state            # environment state vector
        self.parent = parent          # parent node
        self.children = {}            # action -> children
        self.N = defaultdict(int)     # visits count
        self.W = defaultdict(float)   # total value
        self.Q = defaultdict(float)   # mean value
        self.P = {}                   # probabilities from policy network

    def is_leaf(self):
        return len(self.children) == 0

class MCTS:
    """
    Monte Carlo Tree Search guided by the RL model output.
    """

    def __init__(self, env, policy_value_fn, c_puct=1.0, num_simulations=50):
        """
        env: environment object
        policy_value_fn: function(state) -> (action_probs, value)
        """
        self.env = env
        self.policy_value_fn = policy_value_fn
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.root = None

    def run(self, state):
        """
        Run MCTS simulations starting from the given state.
        Returns:
            best_action: actions with highest visit count
            root_value: estimated value of the root
        """
        if self.root is None or not np.array_equal(self.root.state, state):
            self.root = MCTSNode(state)
        
        for _ in range(self.num_simulations):
            sim_env = copy.deepcopy(self.env)
            node = self.root
            path = [node]

            # 1. Selection
            actions_taken = []
            while not node.is_leaf():
                action, node = self.select(node)
                sim_env.step(action)
                path.append(node)
                actions_taken.append(action)
            
            # 2. Expansion
            leaf_state = sim_env.encode_state()
            action_probs, leaf_value = self.policy_value_fn(leaf_state)
            valid = sim_env.valid_actions()
            priors = {a: action_probs[a] for a in valid if a in action_probs}
            if not priors and valid:
                p = 1.0 / len(valid)
                priors = {a: p for a in valid}
            
            node.P = priors

            for a in valid:
                if a not in node.children and a is not None:
                    temp_env = copy.deepcopy(sim_env)
                    next_state, _, _, _ = temp_env.step(a)
                    node.children[a] = MCTSNode(next_state, parent=node)

            # 3. Backup
            self.backup(path, leaf_value)

        # Return action with highest visit count
        if self.root.children:
            counts = {a: self.root.N[a] for a in self.root.children.keys()}
            root_value = np.mean([self.root.Q[a] for a in self.root.children])
            if counts:
                return max(counts, key=counts.get), root_value
            
        valid_actions = self.env.valid_actions()
        if valid_actions:
            best_action = random.choice(valid_actions)
            _, root_value = self.policy_value_fn(state)
            return best_action, root_value
        else:
            _, root_value = self.policy_value_fn(state)
            return None, root_value

    def select(self, node):
        """Select children with highest PUCT value."""
        best_score = -float('inf')
        best_action = None
        best_child = None

        N_sum = sum(node.N.values()) + 1
        for action, child in node.children.items():
            Q = node.Q[action]
            N = node.N[action]
            P = node.P.get(action, 0.0)
            U = self.c_puct * P * math.sqrt(N_sum) / (1 + N)
            score = Q + U
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child
    
    def backup(self, path, value):
        """Backpropagate the value up the path."""
        for i in range(len(path) - 1, 0, -1):
            child = path[i]
            parent = path[i-1]

            action_taken = None
            for a, c in parent.children.items():
                if c is child:
                    action_taken = a
                    break
            if action_taken is None:
                continue

            parent.N[action_taken] += 1
            parent.W[action_taken] += value
            parent.Q[action_taken] = parent.W[action_taken] / parent.N[action_taken]
