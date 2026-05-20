"""
https://github.com/hzyu17/PCEM-PO/blob/master/scripts/pcem_momentum.py
PCEM with momentum, fixed eta, temperature schedule, z-scored elite weights and minimum-control penalty.
    sampling   eps = ±(L z) * std_k                    (identical to PCEM; cosine std schedule)
    temp_k     = temperature * (temperature_final / temperature) ** progress_k
    total_m    = energy_m / temp_k + w * <eps_m, R mean> + min_control_weight * Σ_t max(0, thr - ||u_m,t||)
    elites     = elite_ratio * num_samples lowest total_m
    weights    = softmax_elites( -gamma * zscore(total_elites) ),   gamma = eta / (1 + eta)  (constant)
    direction  = Σ weights * knots - mean
    m          = momentum_decay * m + (1 - momentum_decay) * direction
    mean      <- clip(mean + ema_alpha * m)

Note:`energy` is the sum of rollouts.costs, so the task cost must be the negative of the original reward.
"""

from typing import Callable, Literal, Optional

import jax
import jax.numpy as jnp
from mujoco import mjx

from hydrax.alg_base import Trajectory
from hydrax.algs.pcem import PCEM, PCEMParams
from hydrax.risk import RiskStrategy
from hydrax.task_base import Task


class PCEMMomentum(PCEM):
    """PCEM with momentum update, equivalent to pcem_momentum.py's PCEMOptimizer."""

    def __init__(
            self,
            task: Task,
            num_samples: int = 4096,
            elite_ratio: float = 0.1,
            std_initial: float = 2.0,
            std_final: float = 0.15,
            eta: float = 1.0,
            temperature: float = 0.25,
            temperature_final: float = 0.05,
            ema_alpha: float = 0.4,
            momentum_decay: float = 0.85,
            smoothness_weight: float = 0.003,
            min_control_threshold: float = 0.5,
            min_control_weight: float = 0.0,
            num_schedule_steps: int = 100,
            include_mean: bool = False,
            num_randomizations: int = 1,
            risk_strategy: RiskStrategy = None,
            seed: int = 0,
            plan_horizon: float = 1.0,
            spline_type: Literal["zero", "linear", "cubic"] = "zero",
            num_knots: int = 4,
            iterations: int = 1,
            ctrl_callback: Optional[Callable[[mjx.Data, jax.Array], jax.Array]] = None
    ) -> None:
        """Initialize the controller.

        Args:
            eta: Fixed proximal step size; gamma = eta / (eta + 1) is constant (0.5 for eta = 1).
            temperature, temperature_final: energy divisor, geometric schedule over `num_schedule_steps`
                updates. It only changes the cost scale relative to the smoothness / min-control terms,
                because the weights are z-scored.
            ema_alpha: step size of the momentum update (mean += ema_alpha * m).
            momentum_decay: decay of the momentum buffer.
            smoothness_weight: weight of <eps, R mean> (smoothness_weigh in the original).
            min_control_threshold, min_control_weight: penalty weight * Σ_t max(0, thr - ||u_t||) on the
                clipped samples. The original's config default weight is 700, which only makes sense for its
                reward scale, so it is disabled (0.0) here by default.
            Other arguments: see PCEM / SamplingBasedController. std_initial, std_final and the iteration
            counter (num_schedule_steps) behave as in PCEM.
        """
        if temperature_final <= 0:
            raise ValueError("temperature_final must be positive")
        super().__init__(
            task,
            num_samples=num_samples,
            elite_ratio=elite_ratio,
            std_initial=std_initial,
            std_final=std_final,
            eta_initial=eta,
            eta_final=eta,  # constant gamma
            temperature=temperature,
            smoothness_weight=smoothness_weight,
            use_adam=False,
            lr=ema_alpha,
            beta1=momentum_decay,
            num_schedule_steps=num_schedule_steps,
            include_mean=include_mean,
            num_randomizations=num_randomizations,
            risk_strategy=risk_strategy,
            seed=seed,
            plan_horizon=plan_horizon,
            spline_type=spline_type,
            num_knots=num_knots,
            iterations=iterations,
            ctrl_callback=ctrl_callback,
        )
        self.temperature_final = temperature_final
        self.min_control_threshold = min_control_threshold
        self.min_control_weight = min_control_weight

    def _temperature(self, step: jax.Array) -> jax.Array:
        n = self.num_schedule_steps
        progress = jnp.zeros(()) if n <= 1 else jnp.minimum(step.astype(jnp.float32) / (n - 1), 1.0)
        return self.temperature * jnp.power(self.temperature_final / max(self.temperature, 1e-8), progress)

    def update_params(self, params: PCEMParams, rollouts: Trajectory) -> PCEMParams:
        """Elite selection on tempered cost, z-scored weights, momentum step."""
        mean = params.mean
        _, gamma = self._schedule(params.step)  # constant: eta_initial == eta_final
        temp = self._temperature(params.step)

        energy = jnp.nan_to_num(jnp.sum(rollouts.costs, axis=1), nan=1e6)  # (num_samples,)
        reg = jnp.einsum("mtd,td->m", params.eps, self.R @ mean)
        violations = jnp.maximum(0.0, self.min_control_threshold - jnp.linalg.norm(rollouts.knots, axis=2))
        total = energy / temp + self.smoothness_weight * reg + self.min_control_weight * jnp.sum(violations, axis=1)

        elites = jnp.argsort(total)[: self.num_elites]
        elite_costs = total[elites]
        z = (elite_costs - jnp.mean(elite_costs)) / jnp.maximum(jnp.std(elite_costs), 1e-4)
        weights = jax.nn.softmax(jnp.clip(-gamma * z, -20.0, 20.0))
        target = jnp.einsum("n,nij->ij", weights, rollouts.knots[elites])

        m = self.beta1 * params.m + (1.0 - self.beta1) * (target - mean)
        new_mean = jnp.clip(mean + self.lr * m, self.task.u_min, self.task.u_max)
        return params.replace(
            mean=jnp.nan_to_num(new_mean, nan=0.0),
            m=jnp.nan_to_num(m, nan=0.0),
            step=params.step + 1,
        )
