import argparse, os, yaml, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data_preprocessing import load_power_data
from .env import EnergyEnv
from .agent import DQNAgent, AgentConfig
from .utils import set_seed, get_device, ensure_dir, plot_series

def train(cfg, data_path):
    set_seed(cfg["seed"])
    device = get_device()

    # Load & split
    df = load_power_data(data_path, resample_rule=cfg.get("resample_rule","1h"))
    n = len(df); split = int(n * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    # Scale features
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df), index=train_df.index, columns=train_df.columns)
    test_scaled  = pd.DataFrame(scaler.transform(test_df),  index=test_df.index,  columns=test_df.columns)

    # Envs
    env_kwargs = dict(
        switching_penalty=cfg.get("switching_penalty",0.02),
        shift_discount=cfg.get("shift_discount",0.80),
        reduce_discount=cfg.get("reduce_discount",0.55),
    )
    train_env = EnergyEnv(train_scaled, train_df, **env_kwargs)
    test_env  = EnergyEnv(test_scaled,  test_df,  **env_kwargs)

    # Agent
    agent_cfg = AgentConfig(
        state_dim=train_scaled.shape[1],
        action_dim=3,
        hidden_sizes=tuple(cfg.get("hidden_sizes",[256,256])),
        lr=cfg.get("learning_rate",1e-3),
        gamma=cfg.get("gamma",0.99),
        batch_size=cfg.get("batch_size",128),
        buffer_size=cfg.get("buffer_size",50_000),
        learning_starts=cfg.get("learning_starts",1000),
        target_update_interval=cfg.get("target_update_interval",1000),
        epsilon_start=cfg.get("epsilon_start",1.0),
        epsilon_end=cfg.get("epsilon_end",0.05),
        epsilon_decay_steps=cfg.get("epsilon_decay_steps",50_000),
        double_dqn=(cfg.get("algo","DoubleDQN").lower()=="doubledqn"),
        device=device
    )
    agent = DQNAgent(agent_cfg)

    # Train loop (single pass over time series)
    losses, rewards = [], []
    obs, _ = train_env.reset()
    for step in range(cfg.get("timesteps",100_000)):
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = train_env.step(action)
        agent.replay.add(obs, action, reward, next_obs, terminated or truncated)
        loss = agent.update()
        if loss is not None:
            losses.append(loss)
        rewards.append(float(reward))
        obs = next_obs
        if terminated or truncated:
            obs, _ = train_env.reset()

    ensure_dir("results/models"); ensure_dir("results/plots")

    # Save model & scaler
    import torch
    torch.save(agent.q.state_dict(), "results/models/model.pt")
    with open("results/models/scaler.pkl","wb") as f:
        pickle.dump(scaler, f)

    # Save plots
    plot_series(rewards, "Training rewards", "results/plots/training_rewards.png")
    if losses:
        plot_series(losses, "Training loss", "results/plots/training_loss.png")

    # Evaluate
    eval_metrics = evaluate(agent, test_env)
    return eval_metrics

def evaluate(agent, env):
    obs, _ = env.reset()
    actions, base_costs, rl_costs, rewards = [], [], [], []
    while True:
        # greedy at eval
        import torch
        with torch.no_grad():
            s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            q = agent.q(s)
            action = int(torch.argmax(q, dim=1).item())
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        base_costs.append(float(info["baseline_cost"]))
        rl_costs.append(float(info["rl_cost"]))
        if terminated or truncated:
            break

    steps = len(actions)
    baseline_total = float(np.sum(base_costs))
    rl_total = float(np.sum(rl_costs))
    savings = baseline_total - rl_total
    pct = (savings / baseline_total) * 100 if baseline_total > 0 else 0.0

    # Plot cumulative
    import matplotlib.pyplot as plt, numpy as np
    cum_b = np.cumsum(base_costs)
    cum_r = np.cumsum(rl_costs)
    ensure_dir("results/plots")
    plt.figure(figsize=(12,5))
    plt.plot(cum_b, label="Baseline cumulative cost")
    plt.plot(cum_r, label="Optimized cumulative cost")
    plt.fill_between(np.arange(steps), cum_r, cum_b, alpha=0.25, label="Savings")
    plt.legend(); plt.xlabel("Step"); plt.ylabel("Cost (proxy)"); plt.title("Cumulative Cost (Baseline vs Optimized)")
    plt.tight_layout(); plt.savefig("results/plots/cumulative_cost.png"); plt.close()

    metrics = {
        "steps": steps,
        "baseline_total": baseline_total,
        "optimized_total": rl_total,
        "savings": savings,
        "pct_savings": pct
    }
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--algo", type=str, default=None, help="Override algo: DQN | DoubleDQN")
    parser.add_argument("--timesteps", type=int, default=None, help="Override timesteps")
    args = parser.parse_args()

    with open(args.config,"r") as f:
        cfg = yaml.safe_load(f)

    if args.algo: cfg["algo"] = args.algo
    if args.timesteps: cfg["timesteps"] = args.timesteps

    m = train(cfg, args.data_path)
    print(f"Test steps: {m['steps']}")
    print(f"Baseline total cost: {m['baseline_total']:.4f}")
    print(f"Optimized total cost: {m['optimized_total']:.4f}")
    print(f"Savings: {m['savings']:.4f} ({m['pct_savings']:.1f}%)")
