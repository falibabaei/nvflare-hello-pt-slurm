# Hello PyTorch — SLURM Edition

This is a **modified version** of the [NVFlare hello-pt example](https://github.com/NVIDIA/NVFlare/tree/main/examples/hello-world/hello-pt), adapted to run federated learning on an HPC cluster with SLURM. The original trains via NVFlare's simulator; this version uses `SlurmLauncher` to submit training jobs to compute nodes via `sbatch`. 

The NVFlare client runs on the **service/workflow node** and launches the actual training script on a **compute node** via `sbatch`. The client and training script communicate through a shared filesystem pipe (`FilePipe`).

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
│  service/workflow Node                                              │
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
| NVFlare Client | `slurm_launcher.py` + NVFlare built-in | service/workflow node |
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

## Starting the Client on the service/workflow Node

Since the service/workflow node has internet access (required to reach the external FL server), run the NVFlare client there. Use `nohup` or `tmux` so the client persists after you logout.

### Option 1: nohup (background, survives logout)

```bash
cd /path/to/provisioned/workspace
nohup ./start.sh > ~/nvflare_client.log 2>&1 &
disown
```

Verify it's running:

```bash
ps aux | grep start.sh
tail -f ~/nvflare_client.log
```

To stop it later:

```bash
pkill -f start.sh
# or find the PID
ps aux | grep start.sh
kill <PID>
```

### Option 2: tmux (interactive, survives logout)

```bash
tmux new -s nvflare-client
cd /path/to/provisioned/workspace
./start.sh
# Press Ctrl+B then D to detach
```

Reattach later:

```bash
tmux attach -t nvflare-client
```

## Submitting a Job as Admin

From a separate terminal (or after reattaching to tmux), use the NVFlare admin provision kit.

### 1. Start the Admin Client

```bash
cd /path/to/admin/provisioned/workspace
./start.sh
```

You should see the admin prompt (e.g. `@>`).

### 2. Submit the Job

Submit the exported job config:

```bash
@> job submit -j /path/to/jobs/job_config_1
```

### 3. Check Job Status

```bash
@> job list
@> job list -m running
```

### 4. Other Useful Admin Commands

```bash
@> server status          # Check server status
@> client status          # Check all clients
@> app list               # List deployed apps
@> job delete -j <job_id> # Cancel a running job
```

### Running Admin in Background (nohup)

If you want the admin client to persist as well:

```bash
cd /path/to/admin/provisioned/workspace
nohup ./start.sh > ~/nvflare_admin.log 2>&1 &
disown
```

Then interact via the log file or restart interactively when needed.


