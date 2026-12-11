# Leader-assisted digital twin synchronization under RSU failure

When a roadside unit (RSU) fails, the digital twin of the vehicles on that stretch of highway stops
receiving updates. In this framework a **leader vehicle** takes over: while it crosses the
defective zone it polls the sensors of the surrounding vehicles (one sensor per time slot, TDMA),
processes the data on board and uploads it to the next working RSU. The scheduler decides, in
every slot, which sensor to poll so that the **weighted age of information (AoI)** of the sensor
types stays as low as possible, subject to the channel, the accuracy of each upload, a maximum
tolerable AoI per sensor type and the leader's CPU.

The repository contains:

- a simulator of the defective zone (vehicle motion, 3GPP highway line-of-sight channel, random
  sample generation, per-sensor-type AoI, CPU backlog);
- an **offline MILP** that gives the optimal schedule with full knowledge of the future (the benchmark);
- **model predictive control (MPC)**, which re-solves the MILP over a short window using only what
  the leader can know;
- a **learned scheduler**, a small neural network trained to imitate MPC (behaviour cloning) that
  decides in milliseconds instead of seconds;
- two baselines, **Max-AoI greedy** and **Proximity greedy**;
- the scripts that produce every result and figure.

The model is described in [docs/model.md](docs/model.md).

## Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                   # a few seconds
```

## Quick start

Evaluate the two greedy baselines on five test scenarios:

```python
from leader_dt.config import SimulationConfig
from leader_dt.evaluation import evaluate
from leader_dt.policies import MaxAoiGreedy, ProximityGreedy

config = SimulationConfig()                      # default setting, see leader_dt/constants.py
for policy in (MaxAoiGreedy(), ProximityGreedy()):
    print(type(policy).__name__, evaluate(policy, config, seeds=range(50000, 50005)))
```

Other settings are applied with `with_setting`, e.g.
`with_setting(SimulationConfig(), "sample_probability=0.2")` or `"sensors_per_vehicle=6"`.

## Reproducing the results

One script runs everything (training, sweeps, figure); every step skips what is already
finished, so it can be stopped and restarted:

```bash
bash reproduce.sh 8                                              # Linux / macOS, 8 worker processes
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -Workers 8   # Windows
```

The output is `results/fig_results.png` (and `.pdf`): (a) convergence of the learned scheduler
over the training epochs with the MILP optimum, (b) average weighted AoI versus the sample
generation probability p, (c) versus the number of sensors per vehicle. The MILP benchmark
dominates the run time (about 10-15 minutes per scenario on one core, 400 scenarios).

The steps, which can also be run on their own:

| Step | Script | Output |
|---|---|---|
| Label training states with MPC | `scripts/build_dataset.py` | `results/datasets/*.npz` |
| Train the learned scheduler (behaviour cloning) | `scripts/train_scheduler.py` | `results/models/*.zip`, `results/convergence.csv` |
| Both, for every value of a swept parameter | `scripts/train_models.py` | one model per value |
| Evaluate policies on the 50 test scenarios | `scripts/run_sweep.py` | one CSV row per scenario |
| Combine sweep files | `scripts/merge_results.py` | merged CSV |
| Draw the figures | `scripts/plot_figures.py` | PNG and PDF |

Every script prints its options with `--help`. Training scenarios use seeds from 1 and the test
scenarios seeds 50000-50049, so they never overlap. The sweep CSVs keep each scenario's result,
so confidence intervals and paired comparisons can be computed from them. MILP runs that stop at
their time limit more than 1% from optimal are left out of the figures.

## Repository layout

```
leader_dt/
  constants.py      default parameters (sensor types, channel, traffic, CPU)
  config.py         configuration dataclasses and sweep settings
  scenario.py       random scenarios: vehicles, sensors, sample generation
  simulator.py      slot dynamics: channel, AoI, CPU backlog
  providers.py      best provider of a sensor type, refresh benefit
  environment.py    Gymnasium environment and the learned scheduler's observation
  evaluation.py     run a policy on scenarios
  policies/
    greedy.py       Max-AoI greedy, Proximity greedy
    milp.py         MILP formulation, offline MILP, MPC
    learned.py      learned scheduler (masked policy network)
scripts/            dataset, training, sweeps, figures
tests/              unit and consistency tests
reproduce.sh, reproduce.ps1
```

## License

MIT, see [LICENSE](LICENSE).
