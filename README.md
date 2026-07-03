# Hello PyTorch — SLURM Edition

This is a **modified version** of the [NVFlare hello-pt example](https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-pt), adapted to run federated learning on an HPC cluster with SLURM. The original trains via NVFlare's simulator; this version uses `SlurmLauncher` to submit training jobs to compute nodes via `sbatch`. 

The NVFlare client runs on the **login node** and launches the actual training script on a **compute node** via `sbatch`. The client and training script communicate through a shared filesystem pipe (`FilePipe`).

## Directory Structure

```
nvflare-hello-pt-slurm/
├── client.py             # Training script (runs on the compute node via sbatch)
├── model.py              # PyTorch model definition (SimpleNetwork)
├── job.py                # Local simulation job recipe (for testing without SLURM)
├── job_slurm.py          # Job recipe that exports config for SLURM deployment
├── slurm_launcher.py     # NVFlare Launcher plugin that submits sbatch jobs
├── requirements.txt      # Dependencies
└── README.md
```

## How It Works

```
┌─────────────────────────────────────────────────────────┐
│  Login Node                                              │
│                                                          │
│  NVFlare Client (flare.init())                           │
│       │                                                  │
│       ├── SlurmLauncher.sbatch() ──► sbatch job queued   │
│       │                                                  │
│       └── FilePipe (reads/writes /tmp/nvflare/slurm_pipe)│
│                                                          │
├─────────────────────────────────────────────────────────┤
│  Compute Node (sbatch allocation)                        │
│                                                          │
│  client.py (training script)                             │
│       │                                                  │
│       ├── flare.init() ──► connects via FilePipe         │
│       ├── flare.receive() ──► gets global model          │
│       ├── trains on CIFAR-10                             │
│       └── flare.send() ──► sends updated model back      │
└─────────────────────────────────────────────────────────┘
```

### Components

| Component | File | Where It Runs |
|-----------|------|---------------|
| NVFlare Client | `slurm_launcher.py` + NVFlare built-in | Login node |
| Training Script | `client.py` | Compute node (via sbatch) |
| Model | `model.py` | Both (imported by client.py) |
| Job Builder | `job_slurm.py` | Anywhere (exports job config) |

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Local Simulation (No SLURM)

For testing without a cluster, use the original `job.py`:

```bash
python job.py
```

This runs both clients and the server in a single process using NVFlare's simulator.

## SLURM Deployment

### 1. Export the Job Config

```bash
python job_slurm.py \
    --slurm_sbatch_options "--partition=gpu --gres=gpu:1 --time=01:00:00" \
    --slurm_venv /path/to/your/venv
```

This exports the job configuration to `jobs/job_config_1/`.

### 2. Submit to the FL Server

From the NVFlare admin client:

```bash
nvflare job submit -j /path/to/jobs/job_config_1
```

The server deploys the app to each client. On each client:

1. The NVFlare client's `SlurmLauncher` writes an sbatch script to `_sbatch_run.sh` inside the app directory.
2. It runs `sbatch _sbatch_run.sh`, which queues the training job.
3. Once the job starts on a compute node, `client.py` runs, calls `flare.init()`, and communicates with the NVFlare client through a `FilePipe` at `/tmp/nvflare/slurm_pipe/`.
4. The training script receives the global model, trains locally, and sends the updated model back.

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--n_clients` | 2 | Number of clients |
| `--num_rounds` | 2 | Number of FL rounds |
| `--batch_size` | 16 | Local training batch size |
| `--epochs` | 2 | Local training epochs |
| `--synthetic_data` | off | Use synthetic data (no download) |
| `--slurm_sbatch_options` | "" | SBatch directives (e.g. `--partition=gpu --gres=gpu:1`) |
| `--slurm_venv` | "" | Path to Python venv on compute nodes |
| `--queue_timeout` | 3600 | Max seconds to wait for sbatch job to start |

### SlurmLauncher Options

The `SlurmLauncher` (in `slurm_launcher.py`) accepts:

- `script`: The command to run on the compute node (e.g. `python3 -u custom/client.py --batch_size 16`)
- `sbatch_options`: Additional `#SBATCH` directives
- `venv_path`: Activate a virtual environment before running the script
- `launch_once`: If `True`, only submit sbatch once; otherwise resubmit each round
- `poll_interval`: Seconds between squeue/sacct polls (default: 10)
- `log_dir`: Directory for sbatch stdout/stderr logs (default: `sbatch_logs/`)


