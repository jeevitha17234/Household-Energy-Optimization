import gradio as gr
import io, yaml, os, pickle, torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import load_power_data
from src.env import EnergyEnv
from src.agent import DQNAgent, AgentConfig

def run(file, algo, timesteps):
    # Load data from uploaded file
    df = load_power_data(file.name)
    n = len(df); split = int(n * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df), index=train_df.index, columns=train_df.columns)
    test_scaled  = pd.DataFrame(scaler.transform(test_df),  index=test_df.index,  columns=test_df.columns)

    # Envs
    train_env = EnergyEnv(train_scaled, train_df)
    test_env  = EnergyEnv(test_scaled,  test_df)

    # Agent
    agent_cfg = AgentConfig(
        state_dim=train_scaled.shape[1],
        action_dim=3,
        double_dqn=(algo == "DoubleDQN")
    )
    agent = DQNAgent(agent_cfg)

    # Train (single pass loop)
    obs, _ = train_env.reset()
    for step in range(int(timesteps)):
        action = agent.select_action(obs)
        next_obs, reward, done, trunc, info = train_env.step(action)
        agent.replay.add(obs, action, reward, next_obs, done or trunc)
        agent.update()
        obs = next_obs
        if done or trunc:
            obs, _ = train_env.reset()

    # Evaluate
    obs, _ = test_env.reset()
    base_costs, rl_costs = [], []
    while True:
        with torch.no_grad():
            s = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            q = agent.q(s); action = int(torch.argmax(q, dim=1).item())
        obs, reward, done, trunc, info = test_env.step(action)
        base_costs.append(float(info["baseline_cost"]))
        rl_costs.append(float(info["rl_cost"]))
        if done or trunc:
            break

    steps = len(base_costs)
    baseline_total = float(np.sum(base_costs))
    rl_total = float(np.sum(rl_costs))
    savings = baseline_total - rl_total
    pct = (savings / baseline_total) * 100 if baseline_total > 0 else 0.0

    # Plot cumulative cost
    cum_b = np.cumsum(base_costs)
    cum_r = np.cumsum(rl_costs)
    plt.figure(figsize=(10,5))
    plt.plot(cum_b, label="Baseline cumulative cost")
    plt.plot(cum_r, label="Optimized cumulative cost")
    plt.fill_between(np.arange(steps), cum_r, cum_b, alpha=0.25, label="Savings")
    plt.legend(); plt.xlabel("Step"); plt.ylabel("Cost (proxy)"); plt.title(f"Cumulative Cost ({algo})")
    buf = io.BytesIO(); plt.tight_layout(); plt.savefig(buf, format="png"); plt.close(); buf.seek(0)

    summary = (
        f"Rows used: {len(df)}\n"
        f"Test steps: {steps}\n"
        f"Baseline total cost: {baseline_total:.4f}\n"
        f"Optimized total cost: {rl_total:.4f}\n"
        f"Savings: {savings:.4f} ({pct:.1f}%)"
    )
    return summary, buf

demo = gr.Interface(
    fn=run,
    inputs=[
        gr.File(label="Upload household_power_consumption.txt"),
        gr.Dropdown(choices=["DQN", "DoubleDQN"], value="DoubleDQN", label="Algorithm"),
        gr.Slider(1_000, 200_000, value=50_000, step=1_000, label="Training timesteps")
    ],
    outputs=[gr.Textbox(label="Metrics"), gr.Image(label="Cumulative Cost Plot")],
    title="Intelligent Energy Cost Optimization",
    description="Upload the text dataset; select algorithm and timesteps; the app trains and plots baseline vs optimized cumulative cost."
)

if __name__ == "__main__":
    demo.launch()
