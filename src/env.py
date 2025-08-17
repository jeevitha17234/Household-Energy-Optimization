import numpy as np
from gymnasium import Env, spaces

class EnergyEnv(Env):
    """
    Observation: numeric & engineered features (scaled externally)
    Action space: 0 = normal, 1 = shift, 2 = reduce
    Reward: negative cost proxy with dynamic price + switching penalty
    """
    metadata = {"render_modes": []}

    def __init__(self, features_df, raw_df, switching_penalty=0.02, shift_discount=0.80, reduce_discount=0.55):
        super().__init__()
        self.features_df = features_df
        self.raw_df = raw_df
        self.features = features_df.values.astype(np.float32)
        self.raw_power = raw_df["Global_active_power"].values.astype(np.float32)
        self.index = features_df.index
        self.n = len(self.features)
        self.t = 0
        self.last_action = 0
        self.switching_penalty = switching_penalty
        self.shift_discount = shift_discount
        self.reduce_discount = reduce_discount

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.features.shape[1],), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self.col_index = {c:i for i,c in enumerate(features_df.columns)}
        self.sin_idx = self.col_index.get("sin_hour", None)
        self.cos_idx = self.col_index.get("cos_hour", None)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.last_action = 0
        return self.features[self.t], {}

    def _dynamic_price(self, obs_vec):
        if self.sin_idx is None or self.cos_idx is None:
            return 1.0
        sin_h = float(obs_vec[self.sin_idx])
        cos_h = float(obs_vec[self.cos_idx])
        # 0.75 .. 1.5 range
        peak = 0.5 * (sin_h + 1.0)
        return 0.75 + 0.75 * peak

    def step(self, action: int):
        obs = self.features[self.t]
        power_kw = float(self.raw_power[self.t])
        price = self._dynamic_price(obs)

        base_cost = power_kw * price

        if action == 0:   # normal
            cost = base_cost
        elif action == 1: # shift
            cost = self.shift_discount * base_cost
        else:             # reduce
            cost = self.reduce_discount * base_cost

        if action != self.last_action:
            cost *= (1.0 + self.switching_penalty)

        reward = -cost
        self.last_action = action

        self.t += 1
        terminated = self.t >= (self.n - 1)
        truncated = False
        next_obs = self.features[self.t] if not terminated else np.zeros_like(obs, dtype=np.float32)
        info = {"baseline_cost": base_cost, "rl_cost": cost, "action": action}
        return next_obs, reward, terminated, truncated, info
