import tensorflow as tf
from tf_agents.environments import tf_py_environment
from tf_agents.networks import actor_distribution_network
from tf_agents.networks import value_network
from tf_agents.agents.ppo import ppo_agent
from tf_agents.replay_buffers import tf_uniform_replay_buffer
from tf_agents.utils import common
from tf_agents.trajectories import trajectory
from tf_agents.policies import policy_saver
import os
import importlib.util

# Handle module import with dash in filename
spec = importlib.util.spec_from_file_location("custom_env", "custom-env.py")
custom_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(custom_env)
WalkablePathEnv = custom_env.WalkablePathEnv

# 1. Hyperparameters
num_iterations = 20000 
collect_episodes_per_iteration = 1
log_interval = 200
learning_rate = 1e-3

# 2. Instantiate Environment
train_py_env = WalkablePathEnv()
eval_py_env = WalkablePathEnv()
train_env = tf_py_environment.TFPyEnvironment(train_py_env)
eval_env = tf_py_environment.TFPyEnvironment(eval_py_env)

# 3. Define Networks (The Brains)
actor_net = actor_distribution_network.ActorDistributionNetwork(
    train_env.observation_spec(),
    train_env.action_spec(),
    fc_layer_params=(64, 64)) # Two hidden layers

value_net = value_network.ValueNetwork(
    train_env.observation_spec(),
    fc_layer_params=(64, 64))

# 4. Define the Agent (PPO)
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

tf_agent = ppo_agent.PPOAgent(
    train_env.time_step_spec(),
    train_env.action_spec(),
    optimizer=optimizer,
    actor_net=actor_net,
    value_net=value_net,
    num_epochs=10,
    summarize_grads_and_vars=False)

tf_agent.initialize()

# 5. Training Logic
print("Start Training...")

# Replay Buffer to store experience
replay_buffer = tf_uniform_replay_buffer.TFUniformReplayBuffer(
    data_spec=tf_agent.collect_data_spec,
    batch_size=train_env.batch_size,
    max_length=1000)

def collect_step(environment, policy, buffer):
    time_step = environment.current_time_step()
    action_step = policy.action(time_step)
    next_time_step = environment.step(action_step.action)
    traj = trajectory.from_transition(time_step, action_step, next_time_step)
    buffer.add_batch(traj)

# Main Loop
for i in range(num_iterations):

    for _ in range(collect_episodes_per_iteration):
        collect_step(train_env, tf_agent.collect_policy, replay_buffer)

    # Train using collected trajectories
    trajectories, _ = replay_buffer.gather_all()
    train_loss = tf_agent.train(trajectories)
    replay_buffer.clear()
    
    if i % log_interval == 0:
        print(f"Iteration {i}: Loss = {train_loss.loss.numpy():.4f}")


policy_dir = os.path.join("models", "rl_navigation_policy")
os.makedirs(policy_dir, exist_ok=True)
saver = policy_saver.PolicySaver(tf_agent.policy)
saver.save(policy_dir)

print(f"Model saved to {policy_dir}")