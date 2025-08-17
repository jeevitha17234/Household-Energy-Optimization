# Intelligent Energy Cost Optimization

Modular project for **energy usage scheduling and cost reduction** using a custom environment and a PyTorch-based agent
supporting both **DQN** and **Double DQN**. Includes a **Gradio** app for interactive runs and visualizations.

## Structure
```
energy-cost-optimization-advanced/
├── app/
│   └── app.py                  # Gradio UI (upload .txt, pick algo, train, visualize)
├── configs/
│   └── config.yaml             # Training & model hyperparameters
├── src/
│   ├── data_preprocessing.py   # Loading, cleaning, resampling, feature engineering
│   ├── env.py                  # Custom EnergyEnv (Gymnasium)
│   ├── agent.py                # PyTorch DQN / Double DQN with Replay Buffer
│   ├── train.py                # Training script (uses YAML config or CLI args)
│   ├── evaluate.py             # Evaluation + plots + metrics
│   └── utils.py                # Helpers (seeding, plots, device selection)
├── results/
│   ├── models/                 # Saved model weights (.pt) + scaler (.pkl)
│   └── plots/                  # Figures saved here
├── data/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

## Dataset
Use the original **household_power_consumption.txt** (semicolon-separated). The project expects "Date" and "Time" columns.
After preprocessing & hourly resampling, you can expect around **34,168 rows of data** depending on coverage.

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### Train (CLI)
```bash
python -m src.train --data_path "data/household_power_consumption.txt" --algo DoubleDQN --timesteps 100000
```

### Evaluate (CLI)
```bash
python -m src.evaluate --data_path "data/household_power_consumption.txt" --weights "results/models/model.pt" --algo DoubleDQN
```

### Launch Gradio
```bash
python app/app.py
```

## Notes
- Select **DQN** for standard TD target, or **DoubleDQN** for decoupled action selection / evaluation.
- Reward is the **negative energy cost proxy** (lower cost → higher reward), with a light **switching penalty**.
- Cumulative **baseline vs optimized cost** and **savings** are plotted and printed.
