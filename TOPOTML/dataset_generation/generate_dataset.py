import os

# Prevent each worker from spawning its own BLAS/OpenMP thread pool.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


from dolfin import set_log_level
set_log_level(40)


import time
import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from simp_base import SIMPSolver


# ============================================================
# CONFIGURATION
# ============================================================

NELX = 100
NELY = 50

MAX_ITER = 500

TOTAL_CASES = 200000
CASES_PER_FILE = 200


N_WORKERS = 60

OUTPUT_DIR = "dataset"

FIELDS_DIR = os.path.join(
    OUTPUT_DIR,
    "fields"
)



# Random parameter ranges
VOLFRAC_RANGE = (0.30, 0.60)
PENAL_RANGE = (2.5, 3.5)
RMIN_RANGE = (1.5, 3.0)

# Original material constants from the base solver
E = 0.3846
NU = 0.5769


# ============================================================
# DIRECTORIES
# ============================================================

os.makedirs(
    FIELDS_DIR,
    exist_ok=True
)




# ============================================================
# RANDOM PROBLEM GENERATOR
# ============================================================

def generate_random_problem(rng):
    volfrac = rng.uniform(
        *VOLFRAC_RANGE
    )

    penal = rng.uniform(
        *PENAL_RANGE
    )

    rmin = rng.uniform(
        *RMIN_RANGE
    )

    # Random load position on right boundary
    load_y = rng.uniform(
        0.0,
        NELY
    )

    # Random load angle
    angle = rng.uniform(
        np.deg2rad(225),
        np.deg2rad(315)
    )

    fx = np.cos(angle)
    fy = np.sin(angle)

    return {
        "volfrac": volfrac,
        "penal": penal,
        "rmin": rmin,
        "load_y": load_y,
        "fx": fx,
        "fy": fy,
        "E": E,
        "nu": NU
    }


# ============================================================
# EMPTY RESULT BUFFERS
# ============================================================

def empty_fields():
    return {
        "support": [],
        "load_x": [],
        "load_y": [],
        "passive": [],

        "density_initial": [],
        "density_final": [],

        "volume_fraction": [],
        "E": [],
        "nu": [],
        "penal": [],
        "rmin": []
    }


def empty_convergence():
    return {
        "case_id": [],
        "iterations": [],
        "runtime": [],

        "final_compliance": [],
        "final_volume": [],
        "final_change": [],

        "converged": [],

        "objective_history": [],
        "volume_history": [],
        "change_history": []
    }


# ============================================================
# SAVE DATASET SHARD
# ============================================================

def save_shard(
    shard_number,
    fields,
    convergence
):

    fields_file = os.path.join(
        FIELDS_DIR,
        "fields_%06d.npz" % shard_number
    )


    # --------------------------------------------------------
    # CNN DATA
    # --------------------------------------------------------

    np.savez_compressed(

        fields_file,

        support=np.asarray(
            fields["support"],
            dtype=np.uint8
        ),

        load_x=np.asarray(
            fields["load_x"],
            dtype=np.float64
        ),

        load_y=np.asarray(
            fields["load_y"],
            dtype=np.float64
        ),

        passive=np.asarray(
            fields["passive"],
            dtype=np.uint8
        ),

        density_initial=np.asarray(
            fields["density_initial"],
            dtype=np.float64
        ),

        density_final=np.asarray(
            fields["density_final"],
            dtype=np.float64
        ),

        volume_fraction=np.asarray(
            fields["volume_fraction"],
            dtype=np.float32
        ),

        E=np.asarray(
            fields["E"],
            dtype=np.float32
        ),

        nu=np.asarray(
            fields["nu"],
            dtype=np.float32
        ),

        penal=np.asarray(
            fields["penal"],
            dtype=np.float32
        ),

        rmin=np.asarray(
            fields["rmin"],
            dtype=np.float32
        )
        ,


    # --------------------------------------------------------
    # CONVERGENCE DATA
    # ------------------------------------------------------

        case_id=np.asarray(
            convergence["case_id"],
            dtype=np.int32
        ),

        iterations=np.asarray(
            convergence["iterations"],
            dtype=np.int32
        ),

        runtime=np.asarray(
            convergence["runtime"],
            dtype=np.float32
        ),

        final_compliance=np.asarray(
            convergence["final_compliance"],
            dtype=np.float32
        ),

        final_volume=np.asarray(
            convergence["final_volume"],
            dtype=np.float32
        ),

        final_change=np.asarray(
            convergence["final_change"],
            dtype=np.float32
        ),

        converged=np.asarray(
            convergence["converged"],
            dtype=np.uint8
        ),

        # Each case can converge in a different number of iterations,
        # so convergence histories are ragged arrays. Store them as
        # object arrays rather than forcing a rectangular float64 array.
        objective_history=np.asarray(
            convergence["objective_history"],
            dtype=object
        ),

        volume_history=np.asarray(
            convergence["volume_history"],
            dtype=object
        ),

        change_history=np.asarray(
            convergence["change_history"],
            dtype=object
        )
    )



def save_to_shard(results, shard):

    fields = empty_fields()
    convergence = empty_convergence()

    for result in results:

        # ----------------------------------------------------
        # Store fields
        # ----------------------------------------------------

        fields["support"].append(
            result["support"]
        )

        fields["load_x"].append(
            result["load_x"]
        )

        fields["load_y"].append(
            result["load_y"]
        )

        fields["passive"].append(
            result["passive"]
        )

        fields["density_initial"].append(
            result["density_initial"]
        )

        fields["density_final"].append(
            result["density_final"]
        )

        fields["volume_fraction"].append(
            result["volume_fraction"]
        )

        fields["E"].append(
            result["E"]
        )

        fields["nu"].append(
            result["nu"]
        )

        fields["penal"].append(
            result["penal"]
        )

        fields["rmin"].append(
            result["rmin"]
        )

        # ----------------------------------------------------
        # Store convergence
        # ----------------------------------------------------

        convergence["case_id"].append(
            result["case_id"]
        )

        convergence["iterations"].append(
            result["iterations"]
        )

        convergence["runtime"].append(
            result["runtime"]
        )

        convergence["final_compliance"].append(
            result["final_compliance"]
        )

        convergence["final_volume"].append(
            result["final_volume"]
        )

        convergence["final_change"].append(
            result["final_change"]
        )

        convergence["converged"].append(
            result["converged"]
        )

        convergence["objective_history"].append(
            result["objective_history"]
        )

        convergence["volume_history"].append(
            result["volume_history"]
        )

        convergence["change_history"].append(
            result["change_history"]
        )

    # --------------------------------------------------------
    # Save the complete shard ONCE
    # --------------------------------------------------------

    save_shard(
        shard,
        fields,
        convergence
    )


# ============================================================
# WORKER: SOLVE ONE CASE
# ============================================================

def run_case(case_data):
    case_number, params = case_data


    # --------------------------------------------------------
    # Create solver
    # --------------------------------------------------------

    solver = SIMPSolver(

        E=params["E"],
        nu=params["nu"],

        nelx=NELX,
        nely=NELY,

        volfrac=params["volfrac"],
        penal=params["penal"],
        rmin=params["rmin"],

        force=(
            np.float64(params["fx"]),
            np.float64(params["fy"])
        ),

        load_region="boundary",

        load_domain="x[0] == nelx && x[1] <= load_y",
        load_domain_params={
            "load_y": np.float64(params["load_y"])
        },

        save_xdmf=False
    )

    # Used only by the dataset export functions.
    solver._dataset_load_y = np.float64(
        params["load_y"]
    )

    # --------------------------------------------------------
    # Run solver
    # --------------------------------------------------------

    start = time.perf_counter()

    result = solver.optimize(
        max_iter=MAX_ITER,
        tolerance=0.01
    )

    runtime = (
        time.perf_counter()
        -
        start
    )

    # --------------------------------------------------------
    # Extract fields
    # --------------------------------------------------------

    initial_density = (
        solver.get_initial_density_grid()
    )

    final_density = (
        solver.get_density_grid()
    )

    support = (
        solver.get_support_grid()
    )

    load_x = (
        solver.get_load_x_grid()
    )

    load_y_grid = (
        solver.get_load_y_grid()
    )

    passive = (
        solver.get_passive_grid()
    )

    # --------------------------------------------------------
    # Extract convergence information
    # --------------------------------------------------------

    iterations = len(
        result["iteration"]
    )

    final_compliance = np.float64(
        result["objective"][-1]
    )

    final_volume = np.float64(
        result["volume"][-1]
    )

    final_change = np.float64(
        result["change"][-1]
    )

    objective_history = np.asarray(
        result["objective"],
        dtype=np.float64
    )

    volume_history = np.asarray(
        result["volume"],
        dtype=np.float64
    )

    change_history = np.asarray(
        result["change"],
        dtype=np.float64
    )

    converged = int(
        final_change <= np.float64(0.01)
    )



    # --------------------------------------------------------
    # Return only serializable NumPy/Python data
    # --------------------------------------------------------

    return {
        "case_id": case_number,

        "support": np.asarray(
            support,
            dtype=np.uint8
        ),

        "load_x": np.asarray(
            load_x,
            dtype=np.float64
        ),

        "load_y": np.asarray(
            load_y_grid,
            dtype=np.float64
        ),

        "passive": np.asarray(
            passive,
            dtype=np.uint8
        ),

        "density_initial": np.asarray(
            initial_density,
            dtype=np.float64
        ),

        "density_final": np.asarray(
            final_density,
            dtype=np.float64
        ),

        "volume_fraction": np.float64(
            params["volfrac"]
        ),

        "E": np.float64(
            params["E"]
        ),

        "nu": np.float64(
            params["nu"]
        ),

        "penal": np.float64(
            params["penal"]
        ),

        "rmin": np.float64(
            params["rmin"]
        ),

        "iterations": iterations,

        "runtime": runtime,

        "final_compliance": final_compliance,

        "final_volume": final_volume,

        "final_change": final_change,

        "converged": converged,

        "objective_history": objective_history,

        "volume_history": volume_history,

        "change_history": change_history
    }


# ============================================================
# DATASET GENERATION
# ============================================================

def main():

    shard = 1

    # Use a deterministic parent RNG
    rng = np.random.default_rng(42)

    # --------------------------------------------------------
    # Generate all problem parameters in the parent process
    # --------------------------------------------------------

    cases = []

    for case_number in range(TOTAL_CASES):

        params = generate_random_problem(rng)

        cases.append(
            (
                case_number,
                params
            )
        )

    print("======================================")
    print("PARALLEL DATASET GENERATION")
    print("Cases:", TOTAL_CASES)
    print("Workers:", N_WORKERS)
    print("Available CPUs:", os.cpu_count())
    print("======================================")

    # --------------------------------------------------------
    # Parallel execution
    # --------------------------------------------------------

    ctx = mp.get_context("spawn")

    all_results = []

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx
    ) as executor:

        # Submit all cases
        futures = [
            executor.submit(run_case, case)
            for case in cases
        ]

        with tqdm(
            total=len(futures),
            desc="Generating cases",
            unit="case",
            dynamic_ncols=True
        ) as progress:

            for future in as_completed(futures):

                try:

                    result = future.result()

                    all_results.append(result)

                    progress.update(1)

                    # ------------------------------------------------
                    # Save every 200 completed cases
                    # ------------------------------------------------

                    if len(all_results) == CASES_PER_FILE:

                        # Completion order may be random.
                        # Sort before saving.
                        all_results.sort(
                            key=lambda item: item["case_id"]
                        )

                        save_to_shard(
                            all_results,
                            shard
                        )

                        shard += 1

                        all_results.clear()

                except Exception as exc:

                    progress.update(1)

                    progress.write(
                        "Worker failed: {}".format(exc)
                    )

    # --------------------------------------------------------
    # Save final partial shard
    # --------------------------------------------------------

    if len(all_results) > 0:

        all_results.sort(
            key=lambda item: item["case_id"]
        )

        save_to_shard(
            all_results,
            shard
        )

        shard += 1

        all_results.clear()

    print("\n======================================")
    print("DATASET GENERATION COMPLETE")
    print("======================================")

if __name__ == "__main__":
    main()
