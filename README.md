# flightlab-rl

[![CI](https://github.com/gustavorubim/flightlab-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/gustavorubim/flightlab-rl/actions/workflows/ci.yml)

`flightlab-rl` is a macOS-first fixed-wing aircraft simulation and reinforcement learning lab for benchmarking classical control and RL on takeoff, landing, and flight-plan-following tasks.

**Simulation research only.** Not for real flight operation or operational guidance.

The repository is deliberately headless-first. The flight dynamics backend owns the authoritative aircraft state; environments, task logic, metrics, controllers, training hooks, and rendering all sit downstream of that state.

This repo is not a game engine. It is a compact research and engineering platform for:

- fixed-wing control
- runway and route guidance
- explicit task-phase logic
- deterministic rollouts
- benchmark-style evaluation
- fast local RL iteration

## Snapshot Gallery

The screenshots below were extracted from the current generated rollout videos in `replays/`.

| Takeoff | Flight Plan | Landing |
| --- | --- | --- |
| ![3D takeoff rollout](docs/assets/readme/takeoff_3d.png) | ![3D flight-plan rollout](docs/assets/readme/flight_plan_3d.png) | ![3D landing rollout](docs/assets/readme/landing_3d.png) |
| Corrected PPO takeoff rollout with positive climb and successful initial climb. | PPO flight-plan rollout in the 3D renderer. | PPO landing rollout in the 3D renderer. Useful for visualization, but landing is still the hardest task and not yet consistently solved. |

## What The Repo Already Does

| Capability | Status | Primary Modules |
| --- | --- | --- |
| Deterministic headless flight dynamics backend | Implemented | `src/flightlab/dynamics` |
| Gymnasium environments for `flight_plan`, `takeoff`, `landing` | Implemented | `src/flightlab/envs` |
| Explicit task phases and decomposed reward shaping | Implemented | `src/flightlab/tasks` |
| Route, runway, and glideslope guidance | Implemented | `src/flightlab/guidance`, `src/flightlab/world` |
| PID baseline controller | Implemented | `src/flightlab/controllers/pid.py` |
| PPO and SAC training hooks via Stable-Baselines3 | Implemented | `src/flightlab/rl` |
| Replay capture to JSON | Implemented | `src/flightlab/render/replay.py` |
| 3D-perspective MP4 rendering from replay | Implemented | `src/flightlab/render/video.py` |
| Benchmark aggregation and per-episode metrics | Implemented | `src/flightlab/metrics/benchmark.py` |
| JSBSim adapter surface | Implemented as optional backend hook | `src/flightlab/dynamics/jsbsim_adapter.py` |

## Quick Start

### Recommended Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e '.[dev]' 'matplotlib>=3.10.0'
```

Install extras as needed:

```bash
uv pip install -e '.[dev,rl]'
uv pip install -e '.[dev,sim]'
uv pip install -e '.[dev,rl,sim]'
```

If you use `zsh`, keep the extras spec quoted like `'.[dev,rl,sim]'` or escape the brackets. Otherwise the shell will expand them before `uv` sees the argument.

### Video Rendering Requirement

MP4 rendering uses `ffmpeg` for encoding:

```bash
brew install ffmpeg
```

### Interpreter Note

Use the repository virtualenv explicitly in commands:

```bash
./.venv/bin/python scripts/benchmark.py --task flight_plan --episodes 5 --seed 7
```

This avoids leaking in Conda or system packages and keeps the behavior reproducible.

### Quality Gate

```bash
./.venv/bin/ruff check .
./.venv/bin/ruff format --check .
./.venv/bin/pytest
```

## Common Workflows

| Goal | Command |
| --- | --- |
| Benchmark a task with a fixed action | `./.venv/bin/python scripts/benchmark.py --task flight_plan --episodes 5 --seed 7` |
| Evaluate the PID baseline | `./.venv/bin/python scripts/eval.py --task flight_plan --seed 42 --steps 250` |
| Print live textual state traces | `./.venv/bin/python scripts/play.py --task takeoff --seed 42 --steps 120` |
| Export replay JSON | `./.venv/bin/python scripts/export_replay.py --task landing --seed 42 --steps 180 --output replays/landing.json` |
| Render replay JSON to MP4 | `./.venv/bin/python scripts/render_replay.py --replay replays/landing.json --output replays/landing.mp4` |
| Train an RL policy | `./.venv/bin/python scripts/train.py --algorithm ppo --task flight_plan --timesteps 300000 --seed 42 --output artifacts/ppo_flight_plan_seed42` |
| Train with reward logging and plots | `./.venv/bin/python scripts/train.py --algorithm sac --task takeoff --timesteps 120000 --seed 42 --output artifacts/takeoff_sac_seed42 --log-dir artifacts/training_plots/sac_takeoff_seed42 --plot-training --eval-episodes 10` |
| Render a trained checkpoint | `./.venv/bin/python scripts/render_policy.py --algorithm ppo --task takeoff --model artifacts/ppo_takeoff_seed42_v3 --seed 42 --steps 400 --video-output replays/takeoff_ppo_seed42_v3.mp4` |

## Mission Control App

A live local mission-control product now lives in [`apps/mission-control`](apps/mission-control). It provides a FastAPI real-time session backend plus a React + Three.js operator console for runway-ready launch, live telemetry, and in-flight route edits.

Quick start:

```bash
python3 apps/mission-control/run.py
```

Docker is still available with `cd apps/mission-control && docker compose up --build`. Full setup, controller registry, checkpoints, and local dev details are documented in [`apps/mission-control/README.md`](apps/mission-control/README.md).

## Technical reference

- [Architecture, interfaces and tasks](docs/technical-reference.md#architecture-overview)
- [CLI workflows](docs/technical-reference.md#cli-workflows-in-detail)
- [RL pipeline and visualization](docs/technical-reference.md#rl-pipeline)
- [Technical appendix and limitations](docs/technical-reference.md#technical-appendix)
- [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

<a id="architecture-overview"></a>
<a id="modularization-diagram"></a>
<a id="package-responsibilities"></a>
<a id="end-to-end-runtime-flow"></a>
<a id="key-design-rule"></a>
<a id="environment-interface"></a>
<a id="action-space"></a>
<a id="observation-space"></a>
<a id="rl-training-artifacts"></a>
<a id="standard-info-payload"></a>
<a id="built-in-tasks"></a>
<a id="flight_plan"></a>
<a id="takeoff"></a>
<a id="landing"></a>
<a id="cli-workflows-in-detail"></a>
<a id="benchmark"></a>
<a id="pid-evaluation"></a>
<a id="live-trace-playback"></a>
<a id="replay-export"></a>
<a id="replay-rendering"></a>
<a id="rl-pipeline"></a>
<a id="high-level-training-flow"></a>
<a id="supported-algorithms"></a>
<a id="recommended-training-commands"></a>
<a id="rendering-a-trained-agent"></a>
<a id="current-training-posture"></a>
<a id="visualization-and-replay-pipeline"></a>
<a id="technical-appendix"></a>
<a id="appendix-a-component-inventory"></a>
<a id="appendix-b-state-action-and-observation-details"></a>
<a id="appendix-c-deterministic-headless-dynamics"></a>
<a id="appendix-d-guidance-and-world-models"></a>
<a id="appendix-e-reward-shaping-and-terminations"></a>
<a id="appendix-f-benchmark-metrics"></a>
<a id="appendix-g-rl-implementation-details"></a>
<a id="appendix-h-replay-and-render-implementation"></a>
<a id="appendix-i-config-surface"></a>
<a id="appendix-j-current-limitations-and-good-next-extensions"></a>
<a id="notes"></a>

The full previous technical sections and diagram material are retained in the [technical reference](docs/technical-reference.md).
