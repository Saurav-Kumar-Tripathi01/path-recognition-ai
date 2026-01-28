"""
Simplified Path Recognition Training using Keras and TensorFlow.
No tf-agents dependency to avoid pygame build issues.
"""

import tensorflow as tf
import numpy as np
import os
import importlib.util

# Handle module import with dash in filename
spec = importlib.util.spec_from_file_location("custom_env", "custom-env.py")
custom_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(custom_env)
WalkablePathEnv = custom_env.WalkablePathEnv

# 1. Hyperparameters
num_episodes = 100
num_iterations_per_episode = 500
learning_rate = 1e-3
discount_factor = 0.99
log_interval = 10

# 2. Create Environment
env = WalkablePathEnv()

# 3. Define Actor-Critic Networks
class ActorNetwork(tf.keras.Model):
    def __init__(self, num_actions=3):
        super(ActorNetwork, self).__init__()
        self.dense1 = tf.keras.layers.Dense(64, activation='relu', input_shape=(5, 5))
        self.flatten = tf.keras.layers.Flatten()
        self.dense2 = tf.keras.layers.Dense(64, activation='relu')
        self.policy_logits = tf.keras.layers.Dense(num_actions)
    
    def call(self, observations):
        x = self.dense1(observations)
        x = self.flatten(x)
        x = self.dense2(x)
        policy_logits = self.policy_logits(x)
        return policy_logits

class ValueNetwork(tf.keras.Model):
    def __init__(self):
        super(ValueNetwork, self).__init__()
        self.dense1 = tf.keras.layers.Dense(64, activation='relu', input_shape=(5, 5))
        self.flatten = tf.keras.layers.Flatten()
        self.dense2 = tf.keras.layers.Dense(64, activation='relu')
        self.value = tf.keras.layers.Dense(1)
    
    def call(self, observations):
        x = self.dense1(observations)
        x = self.flatten(x)
        x = self.dense2(x)
        value = self.value(x)
        return value

# Initialize networks
actor_net = ActorNetwork(num_actions=3)
value_net = ValueNetwork()

# Optimizers
actor_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
value_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

def select_action(observation):
    """Select action using actor network."""
    observation = np.expand_dims(observation, axis=0).astype(np.float32)
    logits = actor_net(observation)
    probabilities = tf.nn.softmax(logits)
    action = tf.random.categorical(logits, num_samples=1)
    return int(action[0, 0]), probabilities[0].numpy()

def compute_returns(rewards, discount_factor):
    """Compute discounted returns."""
    returns = []
    cumulative_return = 0
    for reward in reversed(rewards):
        cumulative_return = reward + discount_factor * cumulative_return
        returns.insert(0, cumulative_return)
    return np.array(returns, dtype=np.float32)

def train_step(observations, actions, returns):
    """Single training step for both actor and value networks."""
    observations = np.array(observations, dtype=np.float32)
    actions = np.array(actions, dtype=np.int32)
    returns = np.array(returns, dtype=np.float32)
    
    # Train value network
    with tf.GradientTape() as tape:
        values = value_net(observations)
        value_loss = tf.reduce_mean(tf.square(returns - tf.squeeze(values)))
    
    value_grads = tape.gradient(value_loss, value_net.trainable_variables)
    value_optimizer.apply_gradients(zip(value_grads, value_net.trainable_variables))
    
    # Train actor network
    with tf.GradientTape() as tape:
        logits = actor_net(observations)
        values = value_net(observations)
        advantages = returns - tf.squeeze(values)
        
        # Policy loss (negative log probability * advantage)
        action_masks = tf.one_hot(actions, depth=3)
        log_probs = tf.nn.log_softmax(logits)
        policy_loss = -tf.reduce_mean(
            tf.reduce_sum(log_probs * action_masks, axis=1) * advantages
        )
    
    actor_grads = tape.gradient(policy_loss, actor_net.trainable_variables)
    actor_optimizer.apply_gradients(zip(actor_grads, actor_net.trainable_variables))
    
    return policy_loss.numpy(), value_loss.numpy()

# 4. Training Loop
print("Starting Training...")
print(f"Total Episodes: {num_episodes}")

episode_rewards = []

for episode in range(num_episodes):
    observations = []
    actions = []
    rewards = []
    
    time_step = env._reset()
    
    for step in range(num_iterations_per_episode):
        observation = time_step.observation
        observations.append(observation)
        
        action, probs = select_action(observation)
        actions.append(action)
        
        time_step = env._step(action)
        reward = time_step.reward
        rewards.append(reward)
        
        if time_step.step_type == 2:  # Terminal step
            break
    
    # Compute returns and train
    returns = compute_returns(rewards, discount_factor)
    policy_loss, value_loss = train_step(observations, actions, returns)
    
    total_reward = sum(rewards)
    episode_rewards.append(total_reward)
    
    if (episode + 1) % log_interval == 0:
        avg_reward = np.mean(episode_rewards[-log_interval:])
        print(f"Episode {episode + 1}/{num_episodes} | "
              f"Reward: {total_reward:.2f} | "
              f"Avg Reward: {avg_reward:.2f} | "
              f"Policy Loss: {policy_loss:.4f} | "
              f"Value Loss: {value_loss:.4f}")

print("Training Complete!")

# 5. Save models
os.makedirs("models", exist_ok=True)
actor_net.save("models/actor_network.h5")
value_net.save("models/value_network.h5")
print("Models saved to models/")

# Save training history
np.save("models/episode_rewards.npy", episode_rewards)
print("Training history saved!")
