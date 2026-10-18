# Booster Deploy

Booster Deploy is a lightweight deployment framework that supports running control policies on Booster robots (sim2real), MuJoCo (sim2sim), and Webots (internal sim2sim). The system adopts many well-established designs from IsaacLab to provide modular abstractions, allowing unified policy execution across both simulated and real robotic platforms.


## Prerequisites

| Environment | Notes |
|-------------|-------|
| Booster firmware >= v1.4 | Required for real robot deployments. |
| Python 3.10+ | Already installed on the robot |
| ROS 2 Humble | Required for `/low_state` + `/joint_ctrl` topics. Already installed on the robot. |
| MuJoCo / Webots | Optional; install if you plan to run the respective simulators. |


## Running Deployments

### Add and list tasks:
   1. Create a subfolder under `tasks/` for your task.
   2. Implement a `Policy`/`PolicyCfg` and provide a `ControllerCfg` referencing the policy.
   3. Place policy checkpoints under `models/` and reference the path in the config.
   4. Register your `ControllerCfg` config in the task registry (see existing tasks for the registration pattern).
   5. Check all available tasks:
      ```bash
      python3 scripts/deploy.py --list
      ```

### Run Sim2Sim (MuJoCo)

- Download and install BoosterAssets:
   - Clone the [booster_assets](https://github.com/BoosterRobotics/booster_assets) which contains Booster robot models and resources.
   - Install booster_assets python helper following the instructions in the repository.

- Install Python dependencies on local machine:
   ```
   pip install -r requirements.txt
   ```

- Launch the task in mujoco:
   ```bash
   python scripts/deploy.py --task <TASK_NAME> --mujoco
   ```

### Run Sim2Real (Real Robots)

**IMPORTANT**: Make sure to install [Booster Firmware](https://booster.feishu.cn/wiki/E3q5wF5SnitXZgkY18Uc8odBnXb) >= v1.4 on the robot before proceeding.

**NOTE**: If you plan to deploy on the T1 Standard Edition robot, you need to choose to deploy on the **motion board** rather than the perception board.

- After you finish testing your task with Sim2Sim locally, copy the project to the robot.

- Install Booster Robotic SDK on robot:
   - Clone the latest [Booster Robotics SDK](https://github.com/BoosterRobotics/booster_robotics_sdk) repository into the robot.
   - Follow the build instructions in the SDK repository.
   - **Important**: Make sure to build and install the Python bindings:
     ```bash
     cd booster_robotics_sdk
     mkdir build && cd build
     cmake .. -DBUILD_PYTHON_BINDING=ON
     make -j$(nproc)
     sudo make install
     ```

- Install Python dependencies on the robot:
   ```
   pip install -r requirements.txt
   ```

- SSH into the robot and start the ROS 2 environment by sourcing the provided setup script:
   ```bash
   source /opt/booster/BoosterRos2Interface/install/setup.bash
   ```

- Launch the task on the robot and follow the prompts shown in the command line..
   ```bash
   python3 scripts/deploy.py --task <TASK_NAME>
   ```

### This fork on K1 (Pikachu)

K1 runs this fork's `main` as pulled, nothing else: `scripts/launch_deploy.sh` of booster_experiments clones it once
(`setup`), pulls it before every launch, refuses a checkout with local changes and records the commit of each trial.
What the robot needs is therefore committed here:

- the genuine controller is read from the ROS topic `/remote_controller_state` (X enters CUSTOM, A starts the policy,
  sticks give the velocity command) as well as from a gamepad or the keyboard. The deploy never switches K1 to DAMP,
  also not when it exits (Ctrl+C, the tilt stop, an error): in CUSTOM K1 holds the last command until the operator's
  L2 + Back;
- the Pikachu models and motions are tracked (`tasks/beyond_mimic/models|motions/k1_pikachu_*`,
  `tasks/pikachu_idle_shuffle/data/`);
- `tasks/k1_idle_kd_experiment`: the 2026-09-25 Idle tasks with the experimental ankle damping;
- the portal (`booster_deploy/controllers/booster_robot_controller.py`) reads K1's mode from `/robot_states`. When K1
  leaves CUSTOM (the operator's L2 + Back), before A or during the policy, it stops the policy and waits for X again,
  so a run restarts from the controller without restarting the deploy; X works from DAMP as well (the joints move from
  where they hang). It refuses X and A without a current `/robot_states`, and X when the `/joint_ctrl` readers are
  missing; it reports a policy that does not start or stops stepping, and exits when the inference process had to be
  stopped by force or ended by itself (the tilt stop). Stop the deploy with SIGINT to its Python after L2 + Back;
- `tasks/pikachu_idle_shuffle`: one policy for the Idle motion and the shuffle walk (`k1_pikachu_idle_shuffle`), with the
  Pikachu head v1 on. Its prepare pose is the Idle frame 0 pose, with the right ankle roll at 0.28, the ankles on
  kp 150 / kd 5 and the elbow pitches at -1.80 inside the firmware's range (see the task): press X while K1 hangs from
  the crane, lower it while a person sets it down so that it stands on its own with the joints held, then press A.
  Check it in MuJoCo with `scripts/check_idle_shuffle_mujoco.py` (`--start crane` follows this procedure);
- `k1_pikachu_neck_check` (same package): the other joints hold the Idle pose and only the neck moves (yaw 15 deg
  left and right, pitch to level and back, small yaw steps) with the policy's neck gains, while K1 hangs, to check the
  neck with the heavy head before the policy runs (`--task neck_check --start hang` in MuJoCo);
- `booster_deploy/utils/motion_trace.py` records the Idle phase of the BeyondMimic Idle tasks when
  `BOOSTER_MOTION_PHASE_MANIFEST` is set (the same file as booster_experiments' `runtime_trace.py`).

`reference.py` and `tasks/pikachu_shuffle_walk/gait.py` are copied unchanged from booster_train, and `motion_trace.py`
from booster_experiments; flake8 skips them.


## Repository Layout

```
booster_deploy/
├─ booster_deploy/           # Controllers, policies, utilities
├─ scripts/                  # Entry-point scripts (deploy.py)
├─ tasks/                    # Task registry and configs
├─ requirements.txt          # Python dependencies
└─ fastdds_profile.xml       # Default FastDDS settings for ROS 2
```

Key modules:
- `booster_deploy/`: Core module providing a unified abstraction for both simulators and physical robots, and handling communication via ROS 2 (implements a /low_state subscriber and a /low_cmd publisher to bridge policies to hardware).
- `booster_deploy/robots/`: Robot configuration modules. This folder contains booster robot configs by defining a `RobotCfg` describing:
    - joint names and body names
    - default joint positions
    - default joint stiffness (`joint_stiffness`) and damping (`joint_damping`)
    - effort limits
    - `mjcf_path` for MuJoCo model loading
    - `prepare_state` (prepare pose, stiffness and damping used when entering custom mode)

 - `tasks/`: User task definitions and implementations. Each task module contains:
    - `Policy`/`PolicyCfg` class implementing the inference logic;
    - a `ControllerCfg` class describing the task configuration including the policy;
    - registering a task with a `ControllerCfg` instance.

   Typical task layout (example):

   ```text
   tasks/my_task/
   ├─ __init__.py        # registers the task via utils.register.register_task
   ├─ task.py            # Policy and ControllerCfg implementation
   ├─ models/            # optional policy checkpoints
   └─ motions/           # optional motion primitives or recordings
   ```
