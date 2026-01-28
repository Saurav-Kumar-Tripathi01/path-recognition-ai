# imports
import numpy as np
import tensorflow as tf

class TimeStep:
    """Simple time step representation."""
    def __init__(self, step_type, observation, reward=0, discount=1.0):
        self.step_type = step_type  # 0: First, 1: Mid, 2: Last
        self.observation = observation
        self.reward = reward
        self.discount = discount

class WalkablePathEnv:
    """Simple walkable path environment without tf-agents dependency."""
    
    def __init__(self):
        # action left -> 0, forward -> 1, right -> 2
        self.action_spec = {
            'shape': (),
            'dtype': np.int32,
            'minimum': 0,
            'maximum': 2,
            'name': 'action'
        }
        # observation: 5x5 grid
        self.observation_spec = {
            'shape': (5, 5),
            'dtype': np.int32,
            'minimum': 0,
            'maximum': 1,
            'name': 'observation'
        }
        # initial state
        self._state = np.zeros((128, 128), dtype=np.int32)
        # map
        self._agent_pos = [64, 127]  # starting at bottom center
        self._episode_ended = False  # episode end flag
    
    def _reset(self):
        """Reset environment and return initial time step."""
        # loading random map
        self._state = np.zeros((128, 128), dtype=np.int32)
        center_path = 64
        for r in range(128):
            center_path += np.random.randint(-1, 2)
            center_path = np.clip(center_path, 10, 118)
            self._state[r, center_path-10:center_path+10] = 1
        
        self._agent_pos = [64, 127]
        self._episode_ended = False
        return TimeStep(step_type=0, observation=self._get_observation())
    
    def _step(self, action):
        """Execute one step within the environment."""
        if self._episode_ended:
            return self._reset()
        
        if action == 0:  # left
            self._agent_pos[0] -= 1
        elif action == 1:  # forward
            self._agent_pos[1] -= 1
        elif action == 2:  # right
            self._agent_pos[0] += 1

        # clipping boundaries
        self._agent_pos[0] = np.clip(self._agent_pos[0], 2, 125)
        self._agent_pos[1] = np.clip(self._agent_pos[1], 0, 127)

        current_pixel_val = self._state[self._agent_pos[1], self._agent_pos[0]]

        if current_pixel_val == 0:
            # off the path
            reward = -10
            self._episode_ended = True
            return TimeStep(step_type=2, observation=self._get_observation(), reward=reward)
        elif self._agent_pos[1] <= 5:
            # reached the top
            reward = 100
            self._episode_ended = True
            return TimeStep(step_type=2, observation=self._get_observation(), reward=reward)
        else:
            # on the path
            reward = 1
            return TimeStep(step_type=1, observation=self._get_observation(), reward=reward, discount=1.0)
    
    def _get_observation(self):
        """Get current observation from agent's perspective."""
        x, y = self._agent_pos
        padded_state = np.pad(self._state, 2, constant_values=0)
        obs = padded_state[y:y+5, x:x+5]
        return obs.astype(np.int32)