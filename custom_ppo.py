import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import sys
import os

# Ensure ContinualBench can be imported
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ContinualBench"))
from continual_bench.envs import ContinualBenchEnv
from ppo_env_wrapper import ContinualBenchGymnasiumWrapper

class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """
    TODO: Implement orthogonal initialization for neural network layers.
    Orthogonal initialization helps in training stability for PPO by keeping variance 
    of activations consistent across layers.
    
    1. Use torch.nn.init.orthogonal_ on the layer's weights with the provided std.
    2. Use torch.nn.init.constant_ on the layer's biases with the bias_const.
    3. Return the modified layer.
    """
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class ActorCritic(nn.Module):
    """
    Actor-Critic network for continuous action spaces.
    """
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        """
        TODO: Initialize the Actor and Critic networks.
        
        CRITIC:
        The Critic should map an observation (obs_dim) to a single value (V-value).
        Create a feed-forward network (nn.Sequential) with:
          - A linear layer from obs_dim to 64 units, wrapped in layer_init()
          - A Tanh activation
          - A linear layer from 64 to 64 units, wrapped in layer_init()
          - A Tanh activation
          - A final linear layer from 64 to 1 unit. *Crucial*: Use layer_init with std=1.0 for the final layer.
        
        ACTOR:
        The Actor should map an observation to the MEAN of the action distribution.
        Create a feed-forward network with:
          - A linear layer from obs_dim to 64 units, wrapped in layer_init()
          - A Tanh activation
          - A linear layer from 64 to 64 units, wrapped in layer_init()
          - A Tanh activation
          - A final linear layer from 64 to act_dim. *Crucial*: Use layer_init with std=0.01 for the final layer 
            (to ensure initial actions are close to zero and random exploration is driven by the std).
            
        LOG STANDARD DEVIATION:
        Create a trainable parameter (nn.Parameter) for the independent log standard deviation 
        of the action distribution. Initialize it to zeros, with shape (1, act_dim).
        """
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x):
        """
        TODO: Pass the state 'x' through the Critic network and return the estimated value.
        """
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        """
        TODO: Return the sampled action, its log probability, distribution entropy, and the state's value.
        
        Steps:
        1. Get the action mean from the Actor network.
        2. Expand your trainable actor_logstd to match the shape of the action_mean.
        3. Convert the logstd to std by taking the exponential.
        4. Create a PyTorch Normal distribution using the mean and std.
        5. If 'action' is None, sample an action from this distribution.
        6. Return the following tuple:
           (action, sum of log probabilities of the action, sum of entropy of the distribution, critic value of x)
           *Hint: sum the log probs and entropy along dimension 1 so you get a scalar per environment.*
        """
        action_mean = self.actor(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)

def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    """
    TODO: Compute Generalized Advantage Estimation (GAE).
    
    Args:
        rewards: Tensor of rewards of shape (num_steps, num_envs)
        values: Tensor of state values of shape (num_steps, num_envs)
        dones: Tensor of done flags of shape (num_steps, num_envs)
        next_value: Value of the next state after the rollout
        next_done: Done flag of the next state
        gamma: Discount factor (gamma)
        gae_lambda: Bias-variance tradeoff parameter (lambda)
        
    Returns:
        advantages: Tensor of computed advantages
        returns: Tensor of computed returns (advantages + values)
        
    Steps to implement:
    1. Initialize an advantages tensor of zeros with the same shape as rewards.
    2. Initialize a variable to keep track of the last GAE lambda value (start at 0).
    3. Loop backwards over the trajectory from the last step (t = num_steps - 1) down to 0:
        a. Determine if the NEXT state is terminal (1.0 - next_done) and its value (next_value).
           If not at the last step, use dones[t+1] and values[t+1] instead.
        b. Compute the TD-error delta: delta = reward[t] + gamma * next_value * non_terminal - value[t]
        c. Compute the advantage for step t: 
           advantage[t] = delta + gamma * gae_lambda * non_terminal * last_gae_lambda
           Update last_gae_lambda to be advantage[t].
    4. Compute the returns as advantages + values.
    5. Return advantages, returns.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae_lambda = 0.0
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - next_done
            next_values = next_value
        else:
            next_non_terminal = 1.0 - dones[t + 1]
            next_values = values[t + 1]
        
        delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
        advantages[t] = last_gae_lambda = delta + gamma * gae_lambda * next_non_terminal * last_gae_lambda
    returns = advantages + values
    return advantages, returns

class PPOAgent:
    def __init__(self, obs_dim, act_dim, lr=3e-4, gamma=0.99, gae_lambda=0.95, 
                 clip_coef=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, device="cpu"):
        self.device = device
        """
        TODO: Initialize the ActorCritic network and move it to the device.
        Initialize an Adam optimizer for the network's parameters with the given learning rate and eps=1e-5.
        Store all hyperparameters (gamma, clip_coef, etc.) as class attributes.
        """
        self.network = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

    def update(self, b_obs, b_actions, b_logprobs, b_advantages, b_returns, b_values, clip_vloss=True):
        """
        TODO: Perform one epoch of PPO update over the given mini-batch.
        
        Steps:
        1. Get new logprobs, entropy, and new values from the network for the given b_obs and b_actions.
        2. Calculate the probability ratio: ratio = exp(new_logprobs - old_logprobs)
        3. Normalize the advantages: b_advantages = (b_advantages - mean) / (std + 1e-8)
        
        4. Calculate Policy Loss:
           a. pg_loss1 = -advantages * ratio
           b. pg_loss2 = -advantages * clipped_ratio (clipped between 1-clip_coef and 1+clip_coef)
           c. pg_loss = max(pg_loss1, pg_loss2).mean()
           
        5. Calculate Value Loss:
           a. Flatten new values to a 1D tensor.
           b. If clip_vloss is True, compute both unclipped MSE and clipped MSE, and take the max.
              Clipped value = b_values + clamp(new_values - b_values, -clip_coef, clip_coef)
           c. v_loss = 0.5 * (mean of chosen squared errors)
           
        6. Calculate Entropy Loss:
           entropy_loss = entropy.mean()
           
        7. Calculate Total Loss:
           total_loss = pg_loss - (ent_coef * entropy_loss) + (vf_coef * v_loss)
           
        8. Perform Backpropagation:
           a. Zero gradients.
           b. Backward pass on total_loss.
           c. Clip gradients using nn.utils.clip_grad_norm_ and max_grad_norm.
           d. Optimizer step.
           
        9. Return a dictionary containing the items for pg_loss, v_loss, entropy, and total_loss.
        """
        _, new_logprobs, entropy, new_values = self.network.get_action_and_value(b_obs, b_actions)
        logratio = new_logprobs - b_logprobs
        ratio = torch.exp(logratio)
        
        with torch.no_grad():
            approx_kl = ((ratio - 1) - logratio).mean().item()
        
        # Policy Loss
        pg_loss1 = -b_advantages * ratio
        pg_loss2 = -b_advantages * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
        pg_loss = torch.max(pg_loss1, pg_loss2).mean()
        
        # Value Loss
        new_values = new_values.view(-1)
        if clip_vloss:
            v_loss_unclipped = (new_values - b_returns) ** 2
            v_clipped = b_values + torch.clamp(
                new_values - b_values,
                -self.clip_coef,
                self.clip_coef,
            )
            v_loss_clipped = (v_clipped - b_returns) ** 2
            v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
            v_loss = 0.5 * v_loss_max.mean()
        else:
            v_loss = 0.5 * ((new_values - b_returns) ** 2).mean()
            
        # Entropy Loss
        entropy_loss = entropy.mean()
        
        # Total Loss
        total_loss = pg_loss - (self.ent_coef * entropy_loss) + (self.vf_coef * v_loss)
        
        # Backpropagation
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        return {
            "pg_loss": pg_loss.item(),
            "v_loss": v_loss.item(),
            "entropy": entropy_loss.item(),
            "total_loss": total_loss.item(),
            "approx_kl": approx_kl
        }

def record_video_gif(env, agent, rms, filename, num_episodes=1, max_steps=500, device="cpu"):
    """
    Runs the agent in the environment and saves an animated GIF of the rollout.
    """
    from PIL import Image
    # Temporarily set environment to render to rgb_array
    original_render_mode = env.render_mode
    env.render_mode = "rgb_array"
    if hasattr(env._env, "render_mode"):
        env._env.render_mode = "rgb_array"
        
    frames = []
    
    for episode in range(num_episodes):
        obs_np, _ = env.reset()
        done = False
        step = 0
        while not done and step < max_steps:
            # Normalize observation
            norm_obs_np = np.clip((obs_np - rms.mean) / np.sqrt(rms.var + 1e-8), -10.0, 10.0)
            obs_tensor = torch.as_tensor(norm_obs_np, dtype=torch.float32, device=device).unsqueeze(0)
            
            with torch.no_grad():
                action, _, _, _ = agent.network.get_action_and_value(obs_tensor)
            
            action_np = action.cpu().numpy()[0]
            obs_np, _, terminated, truncated, info = env.step(action_np)
            done = terminated or truncated
            step += 1
            
            # Capture frame
            frame = env.render()
            if frame is not None:
                frames.append(Image.fromarray(frame))
                
    # Restore original render modes
    env.render_mode = original_render_mode
    if hasattr(env._env, "render_mode"):
        env._env.render_mode = original_render_mode
        
    if frames:
        # Save GIF
        frames[0].save(filename, save_all=True, append_images=frames[1:], duration=40, loop=0)
        print(f"Saved simulation recording to {filename}", flush=True)
    else:
        print("No frames captured for recording.", flush=True)

def train_ppo_example(env, total_timesteps=10000, num_steps=2048, batch_size=64, n_epochs=10, device="cpu", render_freq=20, load_path=None):
    """
    Implement the PPO training loop.
    """
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = PPOAgent(obs_dim, act_dim, device=device)
    
    rms = RunningMeanStd(shape=(obs_dim,))
    
    # Load model checkpoint if it exists
    if load_path and os.path.exists(load_path):
        agent.network.load_state_dict(torch.load(load_path, map_location=device))
        print(f"Loaded model weights from {load_path}", flush=True)
        rms_path = load_path.replace(".pth", "_rms.npz")
        if os.path.exists(rms_path):
            data = np.load(rms_path)
            rms.mean = data["mean"]
            rms.var = data["var"]
            rms.count = data.get("count", 1e-4)
            print(f"Loaded observation statistics from {rms_path}", flush=True)
    
    obs = torch.zeros((num_steps, 1, obs_dim), device=device)
    actions = torch.zeros((num_steps, 1, act_dim), device=device)
    logprobs = torch.zeros((num_steps, 1), device=device)
    rewards = torch.zeros((num_steps, 1), device=device)
    dones = torch.zeros((num_steps, 1), device=device)
    values = torch.zeros((num_steps, 1), device=device)
    
    next_obs_np, _ = env.reset()
    rms.update(next_obs_np.reshape(1, -1))
    norm_obs_np = np.clip((next_obs_np - rms.mean) / np.sqrt(rms.var + 1e-8), -10.0, 10.0)
    next_obs = torch.as_tensor(norm_obs_np, dtype=torch.float32, device=device).unsqueeze(0)
    next_done = torch.zeros(1, device=device)
    
    initial_lr = agent.optimizer.param_groups[0]["lr"]
    num_updates = total_timesteps // num_steps
    target_kl = 0.015
    
    for update in range(1, num_updates + 1):
        # Learning rate annealing
        frac = 1.0 - (update - 1.0) / num_updates
        lrnow = frac * initial_lr
        agent.optimizer.param_groups[0]["lr"] = lrnow
        
        # Periodically record simulation video to show the progress
        if update == 1 or update % 10 == 0 or update == num_updates:
            gif_filename = f"simulation_update_{update}.gif"
            print(f"Recording simulation video at update {update}...", flush=True)
            record_video_gif(env, agent, rms, gif_filename, num_episodes=1, max_steps=500, device=device)
            # Save checkpoint
            checkpoint_path = f"ppo_model_checkpoint.pth"
            torch.save(agent.network.state_dict(), checkpoint_path)
            np.savez("ppo_model_checkpoint_rms.npz", mean=rms.mean, var=rms.var, count=rms.count)
            print(f"Checkpoint saved to {checkpoint_path} and ppo_model_checkpoint_rms.npz", flush=True)
            
        for step in range(num_steps):
            obs[step] = next_obs
            dones[step] = next_done
            
            with torch.no_grad():
                action, logprob, _, value = agent.network.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob
            
            action_np = action.cpu().numpy()[0]
            next_obs_np, reward, terminated, truncated, info = env.step(action_np)
            if getattr(env, "render_mode", None) == "human" and (step % render_freq == 0 or step == num_steps - 1):
                env.render()
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)
            
            done = terminated or truncated
            if done:
                next_obs_np, _ = env.reset()
            rms.update(next_obs_np.reshape(1, -1))
            norm_obs_np = np.clip((next_obs_np - rms.mean) / np.sqrt(rms.var + 1e-8), -10.0, 10.0)
            next_obs = torch.as_tensor(norm_obs_np, dtype=torch.float32, device=device).unsqueeze(0)
            next_done = torch.as_tensor([float(done)], dtype=torch.float32, device=device)
            
        with torch.no_grad():
            next_value = agent.network.get_value(next_obs).flatten()
        advantages, returns = compute_gae(rewards, values, dones, next_value, next_done, agent.gamma, agent.gae_lambda)
        
        b_obs = obs.reshape(-1, obs_dim)
        b_actions = actions.reshape(-1, act_dim)
        b_logprobs = logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        
        # Batch-level advantage normalization
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        batch_indices = np.arange(num_steps)
        epoch_losses = []
        for epoch in range(n_epochs):
            np.random.shuffle(batch_indices)
            epoch_kls = []
            kl_stopped = False
            for start in range(0, num_steps, batch_size):
                end = start + batch_size
                m_indices = batch_indices[start:end]
                
                mb_obs = b_obs[m_indices]
                mb_actions = b_actions[m_indices]
                mb_logprobs = b_logprobs[m_indices]
                mb_advantages = b_advantages[m_indices]
                mb_returns = b_returns[m_indices]
                mb_values = b_values[m_indices]
                
                losses = agent.update(mb_obs, mb_actions, mb_logprobs, mb_advantages, mb_returns, mb_values)
                epoch_losses.append(losses)
                if "approx_kl" in losses:
                    epoch_kls.append(losses["approx_kl"])
            
            if epoch_kls and np.mean(epoch_kls) > target_kl:
                kl_stopped = True
                break
                
        avg_pg_loss = np.mean([x["pg_loss"] for x in epoch_losses])
        avg_v_loss = np.mean([x["v_loss"] for x in epoch_losses])
        avg_entropy = np.mean([x["entropy"] for x in epoch_losses])
        avg_total_loss = np.mean([x["total_loss"] for x in epoch_losses])
        print(f"Update {update}/{num_updates} | "
              f"Mean Reward: {rewards.mean().item():.4f} | "
              f"PG Loss: {avg_pg_loss:.4f} | "
              f"V Loss: {avg_v_loss:.4f} | "
              f"Entropy: {avg_entropy:.4f} | "
              f"Total Loss: {avg_total_loss:.4f} | "
              f"LR: {agent.optimizer.param_groups[0]['lr']:.6f}"
              + (f" | KL Stopped" if kl_stopped else ""), flush=True)
              
    # Save final model weights and normalization stats
    final_path = "ppo_model.pth"
    torch.save(agent.network.state_dict(), final_path)
    np.savez("ppo_model_rms.npz", mean=rms.mean, var=rms.var, count=rms.count)
    print(f"Saved final model to {final_path} and stats to ppo_model_rms.npz", flush=True)
    return agent

if __name__ == "__main__":
    print("Testing custom PPO on ContinualBench 'faucet' task...", flush=True)
    
    # 1. Initialize ContinualBenchEnv with render_mode='rgb_array' (or 'human' to see the 3D scene) and a seed.
    render_mode = "human" if "--render" in sys.argv or "-r" in sys.argv else "rgb_array"
    base_env = ContinualBenchEnv(render_mode=render_mode, seed=42)
    
    # 2. Set the task to 'faucet'
    base_env.set_task("faucet")
    
    # 3. Wrap the env in ContinualBenchGymnasiumWrapper
    env = ContinualBenchGymnasiumWrapper(base_env, "faucet")
    
    device = "cpu"
    print(f"Using device: {device}", flush=True)
    
    # Parse load path if resuming
    load_path = None
    if "--load" in sys.argv:
        idx = sys.argv.index("--load")
        if idx + 1 < len(sys.argv):
            load_path = sys.argv[idx + 1]
    elif os.path.exists("ppo_model_checkpoint.pth"):
        load_path = "ppo_model_checkpoint.pth"
        print("Found existing checkpoint: ppo_model_checkpoint.pth. Resuming from it.", flush=True)
        
    print("Starting Training...", flush=True)
    agent = train_ppo_example(env, total_timesteps=102400, num_steps=2048, batch_size=64, n_epochs=4, device=device, render_freq=20, load_path=load_path)
    print("Test finished successfully.", flush=True)
