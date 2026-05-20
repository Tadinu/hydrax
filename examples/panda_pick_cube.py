import os
import argparse
from typing import Optional
import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from xvfbwrapper import Xvfb
import mesh_to_sdf  # This must be imported before OpenGL is imported (so before all)

# jax
# import jax
# jax.config.update("jax_enable_x64", True)

# MuJoCo
import mujoco as mj
from evosax.algorithms.distribution_based import Sep_CMA_ES

# Hydrax
from hydrax import ROOT, BackendType
from hydrax.algs import CEM, ICEM, PCEM, PCEMMomentum, MPPI, Evosax, PredictiveSampling, DIAL, MTP
from hydrax.simulation.asynchronous import run_interactive as async_run_interactive
from hydrax.simulation.deterministic import run_interactive as sync_run_interactive
# from hydrax.tasks.panda.panda_open_cabinet_env import PandaOpenCabinetEnv
from hydrax.tasks.panda.panda_pick_task import PandaPickEnv
from hydrax.risk import BestCase

# mjmanip
from mjmanip.control.fabrics.fabrics.arm_hand_pose_fabric import ArmHandPoseFabricConfig

FABRICS_CONFIGS_DIR = f"{ROOT}/control/fabrics/configs"

cs = ConfigStore.instance()
cs.store(name="panda_leap_mujoco", node=ArmHandPoseFabricConfig)

cfg_name = "panda_leap_mujoco"

fabrics_cfg = None


@hydra.main(version_base=None, config_path=FABRICS_CONFIGS_DIR, config_name=cfg_name)
def fetch_fabric_config(cfg: Optional[DictConfig] = None) -> None:
    global fabrics_cfg
    fabrics_cfg = OmegaConf.to_object(cfg)
    assert isinstance(fabrics_cfg, ArmHandPoseFabricConfig)
    # print(OmegaConf.to_yaml(fabrics_cfg))


def main(record_video: bool = False) -> None:
    # Define the task (cost and dynamics)
    use_ctrl_callback = False
    fetch_fabric_config()
    task = PandaPickEnv(name="Panda pick",
                        # NOTE: Fabrics currently is not working due to failed FFI call from JAX -> Warp
                        # fabrics_cfg=fabrics_cfg if use_ctrl_callback else None,
                        use_ctrl_callback=use_ctrl_callback,
                        backend_type=BackendType.MJX_WARP)

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Run an interactive simulation of the cube rotation task."
    )
    subparsers = parser.add_subparsers(
        dest="algorithm", help="Sampling algorithm (choose one)"
    )
    subparsers.add_parser("ps", help="Predictive Sampling")
    subparsers.add_parser("mppi", help="Model Predictive Path Integral Control")
    subparsers.add_parser("cem", help="Cross-Entropy Method")
    subparsers.add_parser("pcem", help="Proximal Cross-Entropy Method")
    subparsers.add_parser("cmaes", help="CMA-ES")
    args = parser.parse_args()

    args.algorithm = "pcem"
    # Set the controller based on command-line arguments
    if args.algorithm == "ps" or args.algorithm is None:
        print("Running predictive sampling")
        ctrl = PredictiveSampling(
            task,
            num_samples=32,
            noise_level=0.2,
            num_randomizations=32,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=4,
        )
    elif args.algorithm == "mppi":
        print("Running MPPI")
        ctrl = MPPI(
            task,
            num_samples=128,
            noise_level=0.2,
            temperature=0.001,
            num_randomizations=8,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=4,
        )
    elif args.algorithm == "cem":
        print("Running CEM")
        ctrl = CEM(
            task,
            num_samples=128,
            num_elites=5,
            sigma_start=0.5,
            sigma_min=0.5,
            num_randomizations=8,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=4,
            # iterations=1,
            ctrl_callback=task.ctrl_callback if use_ctrl_callback else None
        )
    elif args.algorithm == "pcem":
        print("Running PCEM")
        ctrl = PCEMMomentum(
            task,
            num_samples=512,
            num_randomizations=8,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=4,
            # iterations=1,
            ctrl_callback=task.ctrl_callback if use_ctrl_callback else None
        )
    elif args.algorithm == "icem":
        print("Running ICEM")
        ctrl = ICEM(
            task,
            num_samples=128,
            num_elites=5,
            sigma_start=0.5,
            sigma_min=0.5,
            num_randomizations=32,
            explore_fraction=0.5,
            # risk_strategy=BestCase(),
            plan_horizon=0.12,
            spline_type="zero",
            num_knots=4,
            iterations=1
        )
    elif args.algorithm == "mtp":
        print("Running MTP")
        ctrl = MTP(
            task,
            num_samples=128,
            m_pts=4,
            num_elites=5,
            sigma_start=0.5,
            sigma_min=0.5,
            sigma_max=1.0,
            beta=1.0,
            alpha=0.1,
            mtp_interpolation="akima",
            plan_horizon=1.0,
            spline_type="zero",
            num_knots=4,
        )
    elif args.algorithm == "cmaes":
        print("Running CMA-ES")
        ctrl = Evosax(
            task,
            Sep_CMA_ES,
            num_samples=128,
            # elite_ratio=0.5,
            num_randomizations=8,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=4,
        )
    elif args.algorithm == "dial":
        print("Running Diffusion-Inspired Annealing for Legged MPC (DIAL)")
        ctrl = DIAL(
            task,
            num_samples=1024,
            noise_level=0.4,
            beta_opt_iter=1.0,
            beta_horizon=1.0,
            temperature=0.001,
            plan_horizon=0.25,
            spline_type="zero",
            num_knots=11,
            iterations=5,
        )
    else:
        parser.error("Invalid algorithm")

    # Define the model used for simulation (with more realistic parameters)
    mj_model = task.mj_model
    mj_data = task.mj_data

    # Run the interactive simulation
    synchronous = True
    if synchronous:
        sync_run_interactive(
            ctrl,
            mj_model,
            mj_data,
            frequency=25,
            fixed_camera_id=None,
            show_traces=False,
            max_traces=1,
            trace_color=[1.0, 1.0, 1.0, 1.0],
            record_video=record_video
        )
    else:
        mj_model.opt.timestep = 0.005
        mj_model.opt.iterations = 100
        mj_model.opt.ls_iterations = 50
        mj_model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        # Delete all internal MjSpecs due to not being `picklable` by multiprocess
        task.delete_specs()
        async_run_interactive(
            ctrl,
            mj_model,
            mj_data
        )


if __name__ == "__main__":
    """
    Run an interactive simulation of the panda picking object.
    """
    headless = True
    print('HEADLESS', headless)
    if headless:
        with Xvfb(width=720, height=480) as xvfb:
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["PYOPENGL_PLATFORM"] = "egl"
            assert os.environ["DISPLAY"] is not None, "Xvfb is required to start in advance!\n"
            "Please use xvfbwrapper. DON'T RUN: `Xvfb :<no> -screen 0 720x480x24` DIRECTLY!"
            print(f"Using Xvfb display: {xvfb.new_display}")
            main(record_video=True)
    else:
        main()
