import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from experiments import (
    setup,
    get_initial_conditions,
    run_scheme,
    run_experiment,
    exact_height,
    relative_error
)

def run_report():
    """
        Runs all analysis and tests for the report and saves the plots.
    """
    # Set up physical parameters
    g = 10
    H = 1e4
    L = 8e6

    # Gravity wave speed
    c = np.sqrt(g * H)

    # Domain crossing time
    T = L / c

    # Numerical parameters
    nx = 40

    # Schemes
    schemes = {
        "Co-located": ("colocated", 0.5),
        "Staggered": ("staggered", 0.5),
        "Crank-Nicolson": ("CN", 0.5),
        "Off-centred CN": ("offcentred", 0.6)
    }


    # Setting up to save plots
    plot_dir = Path(__file__).resolve().parent / "plots"
    plot_dir.mkdir(exist_ok=True)


    def save_plot(filename):

        plt.savefig(
            plot_dir / f"{filename}.pdf",
            dpi=300,
            bbox_inches="tight"
        )


    # EXPERIMENT 1: co-located vs staggered snapshot

    print("Running Experiment 1: Snapshot comparison")

    cg = 0.5
    endTime = 0.25 * T

    x, dx, dt, nt, cg_actual = setup(
        g, H, L, nx, cg, endTime
    )

    plt.figure(figsize=(9, 5))

    # Exact solution
    h_exact = exact_height(x, endTime, L, g, H)

    plt.plot(
        x / 1000,
        h_exact,
        'k--',
        label="Exact"
    )

    # Numerical solutions
    for scheme in ["colocated", "staggered"]:

        h0, u0 = get_initial_conditions(
            x, L, dx, scheme, mode="pulse"
        )

        h, u, runtime = run_scheme(
            scheme, h0, u0,
            g, H, dx, dt, nt
        )

        plt.plot(
            x / 1000,
            h,
            label=scheme.capitalize()
        )

    plt.xlabel("x (km)")
    plt.ylabel("Height perturbation (m)")
    plt.title(
        f"Co-located vs Staggered: cg = {cg_actual:.2f}"
    )
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("experiment1_snapshot")


    # EXPERIMENT 2: Computational modes plot

    print("Running Experiment 2: Computational modes")

    cg = 0.5
    endTime = 0.1 * T

    x, dx, dt, nt, cg_actual = setup(
        g, H, L, nx, cg, endTime
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4),
        sharey=True
    )

    for ax, scheme in zip(
        axes, ["colocated", "staggered"]
    ):

        h0, u0 = get_initial_conditions(
            x, L, dx, scheme,
            mode="computational"
        )

        h, u, runtime = run_scheme(
            scheme, h0, u0,
            g, H, dx, dt, nt
        )

        ax.plot(
            x / 1000,
            h0,
            'k--',
            label="Initial"
        )

        ax.plot(
            x / 1000,
            h,
            label="Final"
        )

        ax.set_title(scheme.capitalize())
        ax.set_xlabel("x (km)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("Height perturbation")

    fig.suptitle(
        f"Computational Modes: cg = {cg_actual:.2f}"
    )

    plt.tight_layout()

    save_plot("experiment2_computational_modes")


    # EXPERIMENT 3: Courant number comparision 1

    print("Running Experiment 3: Courant number comparison")

    endTime = 0.25 * T

    courant_numbers = [
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0
    ]

    results = run_experiment(
        schemes,
        courant_numbers,
        g, H, L, nx, endTime,
        mode="pulse"
    )


    # Plots Error vs Courant number
    plt.figure(figsize=(9, 5))

    for name in schemes:

        cg_values = [
            r["cg"] for r in results[name]
        ]

        errors = [
            r["error"] for r in results[name]
        ]

        plt.semilogy(
            cg_values,
            errors,
            "o-",
            label=name
        )

    plt.xlabel("Gravity-wave Courant number")
    plt.ylabel("Relative L2 error")
    plt.title("Accuracy vs Courant Number")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.ylim(0.01,1)
    plt.xlim(0,3)

    save_plot("experiment3_error_vs_courant")


    # Plots the snapshots at Courant 0.5 and 2.0
    snapshot_cg = [0.5, 2.0]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, target_cg in zip(axes, snapshot_cg):
        ax.set_ylim(-18, 18)
        # Find closest Courant number
        index = np.argmin(
            np.abs(
                np.array(courant_numbers) - target_cg
            )
        )

        h_exact = exact_height(
            x, endTime, L, g, H
        )

        ax.plot(
            x / 1000,
            h_exact,
            'k--',
            label="Exact"
        )

        for name in schemes:

            h = results[name][index]["h"]

            ax.plot(
                x / 1000,
                h,
                label=name
            )

        actual_cg = results["Co-located"][index]["cg"]

        ax.set_title(
            f"Courant = {actual_cg:.2f}"
        )

        ax.set_xlabel("x (km)")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Height perturbation (m)")
    axes[1].legend()

    plt.tight_layout()

    save_plot("experiment3_snapshots")


    # EXPERIMENT 4: Runtime vs error

    print("Running Experiment 4: Runtime vs error")

    # Higher resolution for timing comparisons
    nx = 160

    endTime = 0.25 * T
    # same courant numbers for all 
    courant_numbers = np.linspace(0.1, 0.9, 20)
    results = run_experiment(
        schemes,
        courant_numbers,
        g, H, L, nx, endTime,
        mode="pulse",
        repeats=20,
        batches=5
    )

    plt.figure(figsize=(9, 5))

    for name in schemes:

        errors = [
            r["error"] for r in results[name]
        ]

        runtimes = [
            r["runtime"] for r in results[name]
        ]

        plt.loglog(
            runtimes,
            errors,
            "o-",
            label=name
        )

    plt.xlabel("Runtime (s)")
    plt.ylabel("Relative L2 error")
    plt.title("Computational Efficiency")
    plt.legend()
    plt.grid(alpha=0.3)


    save_plot("experiment4_runtime_vs_error")


    # EXPERIMENT 4B: min runtime for target accuracy

    from time import perf_counter

    print("Running Experiment 4B: Target accuracy")

    # Experimental parameters
    nx = 160
    endTime = 0.25 * T

    target_error = 0.05

    # Scheme-specific Courant number ranges
    courant_ranges = {
        "Co-located": np.linspace(0.1, 1.9, 30),
        "Staggered": np.linspace(0.1, 0.9, 30),
        "Crank-Nicolson": np.linspace(0.1, 4.0, 40),
        "Off-centred CN": np.linspace(0.1, 4.0, 40)
    }

    results_efficiency = {}

    for name, (scheme, alpha) in schemes.items():

        print(f"\nRunning {name}")

        results_efficiency[name] = []

        for cg in courant_ranges[name]:

            # Numerical setup
            x, dx, dt, nt, cg_actual = setup(
                g, H, L, nx, cg, endTime
            )

            # Initial conditions
            h0, u0 = get_initial_conditions(
                x, L, dx, scheme, mode="pulse"
            )

            h, u, median_runtime = run_scheme(
                scheme, h0, u0,
                g, H, dx, dt, nt,
                alpha=alpha,
                repeats=20,
                batches=5
            )
            
            # Analytical solution
            h_exact = exact_height(
                x, endTime, L, g, H
            )

            # Relative L2 error
            error = relative_error(h, h_exact)

            # Store results
            results_efficiency[name].append({
                "cg": cg_actual,
                "error": error,
                "runtime": median_runtime,
                "nt": nt
            })


    # To find the fastest run meeting target accuracy

    best_results = {}

    for name, results in results_efficiency.items():

        # Only retain configurations meeting target
        valid = [
            r for r in results
            if np.isfinite(r["error"])
            and r["error"] < target_error
        ]

        if len(valid) > 0:

            # Find configuration with minimum runtime
            best = min(
                valid,
                key=lambda r: r["runtime"]
            )

            best_results[name] = best

            print(f"\n{name}")
            print(f"  Best Courant number: {best['cg']:.3f}")
            print(f"  Relative error: {best['error']:.5f}")
            print(f"  Runtime: {best['runtime']:.6f} s")
            print(f"  Number of steps: {best['nt']}")

        else:

            best_results[name] = None

            print(
                f"\n{name}: No configuration met "
                f"the target error of {target_error}"
            )


    plt.figure(figsize=(9, 5))

    for name, results in results_efficiency.items():

        runtimes = [r["runtime"] for r in results]
        errors = [r["error"] for r in results]

        plt.loglog(
            runtimes,
            errors,
            "o",
            label=name
        )

    # Target accuracy
    plt.axhline(
        target_error,
        color="black",
        linestyle="--",
        label="Target error"
    )

    plt.xlabel("Runtime (s)")
    plt.ylabel("Relative L2 error")
    plt.title("Computational Efficiency")
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("experiment4B_runtime_vs_error")


    # Extract schemes that met the target
    valid_names = [
        name for name, result in best_results.items()
        if result is not None
    ]

    min_runtimes = [
        best_results[name]["runtime"]
        for name in valid_names
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        valid_names,
        min_runtimes
    )

    plt.ylabel("Minimum runtime (s)")
    plt.title(
        f"Minimum Runtime for Relative L2 Error < {target_error}"
    )

    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_plot("experiment4B_minimum_runtime")



    plt.figure(figsize=(9, 5))

    for name, results in results_efficiency.items():

        cg_values = [r["cg"] for r in results]
        errors = [r["error"] for r in results]

        plt.plot(
            cg_values,
            errors,
            "o-",
            label=name
        )

    plt.axhline(
        0.05,
        color="black",
        linestyle="--",
        label="Target error"
    )

    plt.xlabel("Courant number")
    plt.ylabel("Relative L2 error")
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot("experiment4B_error_vs_courant")

    print("All experiments completed.")
    print(f"Plots saved to: {plot_dir}")

run_report()