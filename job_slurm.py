"""
Build and export an NVFlare job that runs training via Slurm sbatch.

Usage:
    # Export the job (for submission to a deployed FL server):
    python job_slurm.py --export --export-dir /tmp/nvflare/jobs \
        --slurm_sbatch_options "--partition=gpu --gres=gpu:1 --time=01:00:00" \
        --slurm_venv /home/se1131/myenv

    # Submit to the running FL server (from admin client):
    nvflare job submit -j /tmp/nvflare/jobs/hello-pt-slurm

    # For local simulation, use the original job.py instead:
    python job.py --launch_external_process
"""
import argparse

from model import SimpleNetwork

from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_opt.pt.client_api_launcher_executor import PTClientAPILauncherExecutor
from nvflare.app_opt.pt.job_config.model import PTModel
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.fuel.utils.constants import Mode
from nvflare.fuel.utils.pipe.file_pipe import FilePipe
from nvflare.app_opt.pt.job_config.base_fed_job  import BaseFedJob
from nvflare.job_config.script_runner import BaseScriptRunner
#from nvflare.recipe import SimEnv, add_experiment_tracking
#from nvflare.recipe.spec import Recipe
#from nvflare.recipe.utils import add_cross_site_evaluation
from nvflare.fuel.utils.pipe.cell_pipe import CellPipe
 

from slurm_launcher import SlurmLauncher


def define_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_clients", type=int, default=2)
    parser.add_argument("--num_rounds", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--synthetic_data", action="store_true")
    parser.add_argument("--train_size", type=int, default=50000)
    parser.add_argument("--test_size", type=int, default=10000)
    parser.add_argument("--train_script", type=str, default="client.py")
    parser.add_argument("--cross_site_eval", action="store_true")
    parser.add_argument("--enable_log_streaming", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--slurm_sbatch_options", type=str, default="",
                        help="SBatch directive options (e.g. '--partition=gpu --gres=gpu:1 --time=01:00:00')")
    parser.add_argument("--slurm_venv", type=str, default="",
                        help="Path to virtual environment to activate on compute node (e.g. /home/se1131/myenv)")
    parser.add_argument("--queue_timeout", type=int, default=3600,
                        help="Max seconds to wait for sbatch job to start running (default: 3600)")
    return parser.parse_args()


def main():
    args = define_parser()

    n_clients = args.n_clients
    num_rounds = args.num_rounds
    batch_size = args.batch_size
    epochs = args.epochs
    train_args = f"--batch_size {batch_size} --epochs {epochs} --num_workers {args.num_workers}"
    if args.synthetic_data:
        train_args += f" --synthetic_data --train_size {args.train_size} --test_size {args.test_size}"

    job = BaseFedJob(name="hello-pt-slurm", min_clients=n_clients)

    # --- Server side: model + FedAvg controller ---
    pt_model = PTModel(
        model=SimpleNetwork(),
      #  allow_numpy_conversion=False,
    )
    result = job.to_server(pt_model, id="persistor")
    persistor_id = result.get("persistor_id", "") if isinstance(result, dict) else ""

    controller = FedAvg(
        num_clients=n_clients,
        num_rounds=num_rounds,
        persistor_id=persistor_id,
    )
    job.to_server(controller)

    # --- Client side: build components manually ---
    # FilePipe communicates via shared filesystem (works across HPC nodes)
    task_pipe = FilePipe(mode=Mode.ACTIVE, root_path="/tmp/nvflare/slurm_pipe")

    launcher = SlurmLauncher(
        script=f"python3 -u custom/{args.train_script} {train_args}",
        sbatch_options=args.slurm_sbatch_options,
        venv_path=args.slurm_venv if args.slurm_venv else None,
        launch_once=False,
    )

    # Pre-create the executor with pipe_id="pipe" and launcher_id="launcher",
    # which are the IDs BaseScriptRunner.add_to_fed_job() will assign.
    executor = PTClientAPILauncherExecutor(
        pipe_id="pipe",
        launcher_id="launcher",
        params_exchange_format=ExchangeFormat.PYTORCH,
        params_transfer_type=TransferType.FULL,
      #  server_expected_format=ExchangeFormat.PYTORCH,
        external_pre_init_timeout=args.queue_timeout,
    )
    launcher = SlurmLauncher(
    script=f"python3 -u custom/{args.train_script} {train_args}",
    sbatch_options=args.slurm_sbatch_options,
    venv_path=args.slurm_venv if args.slurm_venv else None,
    launch_once=False,
)
    script_runner = BaseScriptRunner(
        script=args.train_script,
        script_args=train_args,
        launch_external_process=True,

        task_pipe=task_pipe,
        launcher=launcher,
        executor=executor,
        #launch_once=False,
    )
   # job.set_config("tensor_min_download_timeout", 600)
  #  job.set_config("max_resends", 3)
    job.to_clients(script_runner)

    # Wrap in Recipe to use existing utilities (tracking, CSE, log streaming)
   # recipe = Recipe(job)
    #add_experiment_tracking(recipe, tracking_type="tensorboard")
   # if args.cross_site_eval:
    #    add_cross_site_evaluation(recipe)
    #if args.enable_log_streaming:
     #   recipe.enable_log_streaming()

    # Recipe.execute() transparently handles --export/--export-dir
    #env = SimEnv(num_clients=n_clients)
    job.export_job("/home/scc/se1131/hello-pt/jobs/job_config_1")
    #run = recipe.execute(env)
    #print()
  #  print("Job Status is:", run.get_status())
    #print("Result can be found in :", run.get_result())
   # print()


if __name__ == "__main__":
    main()
