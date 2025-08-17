import argparse, yaml, pickle, os
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from .data_preprocessing import load_power_data
from .env import EnergyEnv
from .agent import DQNAgent, AgentConfig
from .utils import set_seed, get_device, ensure_dir

def main(args):
    with open(args.config,"r") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed",42))
    device = get_device()

    # Data
    df = load_power_data(args.data_path, resample_rule=cfg.get("resample_rule","1h"))
    n = len(df); split = int(n * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]

    # Load scaler if available, else fit on train
    scaler_path = args.scaler if args.scaler else "results/models/scaler.pkl"
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    else:
        scaler = StandardScaler().fit(train_df)

    train_scaled = pd.DataFrame(scaler.transform(train_df), index=train_df.index, columns=train_df.columns)
    test_scaled  = pd.DataFrame(scaler.transform(test_df),  index=test_df.index,  columns=test_df.columns)

    env_kwargs = dict(
        switching_penalty=cfg.get("switching_penalty",0.02),
        shift_discount=cfg.get("shift_discount",0.80),
        reduce_discount=cfg.get("reduce_discount",0.55),
    )
    test_env  = EnergyEnv(test_scaled,  test_df,  **env_kwargs)

    # Agent
    agent_cfg = AgentConfig(
        state_dim=test_scaled.shape[1],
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
    agent.q.load_state_dict(torch.load(args.weights, map_location=device))

    # Evaluate
    from .train import evaluate
    metrics = evaluate(agent, test_env)
    print(f"Test steps: {metrics['steps']}")
    print(f"Baseline total cost: {metrics['baseline_total']:.4f}")
    print(f"Optimized total cost: {metrics['optimized_total']:.4f}")
    print(f"Savings: {metrics['savings']:.4f} ({metrics['pct_savings']:.1f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--weights", type=str, default="results/models/model.pt")
    parser.add_argument("--scaler", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    main(args)
