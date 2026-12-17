import numpy as np
from scipy.linalg import lu_factor
from time import perf_counter

from schemes import (
    initial_conditions,
    colocated_step,
    staggered_step,
    crank_nicolson_step,
    crank_nicolson_matrix,
    run_simulation
)


# --------------------------------------------------
# 1. Numerical setup
# --------------------------------------------------

def setup(g, H, L, nx, cg, endTime):

    dx = L / nx

    # Desired time step
    dt_target = cg * dx / np.sqrt(g*H)

    # Number of time steps
    nt = max(1, round(endTime / dt_target))

    # Adjust dt to reach endTime exactly
    dt = endTime / nt

    # Actual Courant number
    cg_actual = np.sqrt(g*H) * dt / dx

    # Periodic grid
    x = np.arange(nx) * dx

    return x, dx, dt, nt, cg_actual


# --------------------------------------------------
# 2. Initial conditions
# --------------------------------------------------

def get_initial_conditions(x, L, dx, scheme, mode="pulse"):

    staggered = scheme != "colocated"

    if mode == "pulse":

        h0, u0 = initial_conditions(
            x, L, dx, staggered=staggered
        )

    elif mode == "computational":

        nx = len(x)

        if nx % 2 != 0:
            raise ValueError(
                "Computational mode requires an even nx"
            )

        h0 = (-1.0)**np.arange(nx)
        u0 = np.zeros(nx)

    else:
        raise ValueError("Unknown initial condition")

    return h0, u0


# --------------------------------------------------
# 3. Run a single numerical scheme
# --------------------------------------------------

def run_scheme(scheme, h0, u0, g, H, dx, dt, nt, alpha=0.5, repeats=1, batches=1):

    kwargs = dict(g=g, H=H, dx=dx, dt=dt)
    runtimes = []
    for batch in range(batches):
        start = perf_counter()
        for repeat in range(repeats):
            

            if scheme == "colocated":

                step = colocated_step

            elif scheme == "staggered":

                step = staggered_step

            elif scheme in ["CN", "offcentred"]:

                step = crank_nicolson_step

                # Construct matrix
                M = crank_nicolson_matrix(
                    len(h0), g, H, dx, dt, alpha
                )

                # LU factorisation
                kwargs["alpha"] = alpha
                kwargs["M"] = lu_factor(M)

            else:
                raise ValueError("Unknown scheme")

            # Run simulation
            h, u = run_simulation(
                step, h0, u0, nt, **kwargs
            )

        # Average time per simulation in this batch
        batch_runtime = (perf_counter() - start) / repeats

        runtimes.append(batch_runtime)

    # Median runtime across repetitions
    median_runtime = np.median(runtimes)

    return h, u, median_runtime


# --------------------------------------------------
# 4. Analytical solution
# --------------------------------------------------

def exact_height(x, t, L, g, H):

    c = np.sqrt(g*H)

    def profile(x):

        x = x % L

        return np.where(
            (x >= L/3) & (x <= 2*L/3),
            0.5*(1 - np.cos(6*np.pi*(x-L/3)/L)),
            0.
        )

    right = profile(x - c*t)
    left = profile(x + c*t)

    return (
        0.5*(right + left)
        + H/(2*c)*(right - left)
    )


# --------------------------------------------------
# 5. Relative L2 error
# --------------------------------------------------

def relative_error(h, h_exact):

    denominator = np.linalg.norm(h_exact)

    if denominator == 0:
        raise ValueError(
            "Exact solution has zero L2 norm"
        )

    return np.linalg.norm(h - h_exact) / denominator


# --------------------------------------------------
# 6. Run multiple schemes and Courant numbers
# --------------------------------------------------

def run_experiment(
    schemes, courant_numbers,
    g, H, L, nx, endTime,
    mode="pulse", repeats=1, batches=1
):

    results = {}

    for name, (scheme, alpha) in schemes.items():

        results[name] = []

        for cg in courant_numbers:

            # Numerical setup
            x, dx, dt, nt, cg_actual = setup(
                g, H, L, nx, cg, endTime
            )

            # Initial conditions
            h0, u0 = get_initial_conditions(
                x, L, dx, scheme, mode=mode
            )

            # Run scheme
            h, u, runtime = run_scheme(
                scheme, h0, u0,
                g, H, dx, dt, nt,
                alpha=alpha,
                repeats=repeats,
                batches=batches
            )

            # Calculate error for pulse experiment
            if mode == "pulse":

                h_exact = exact_height(
                    x, endTime, L, g, H
                )

                error = relative_error(h, h_exact)

            else:
                error = None

            # Store results
            results[name].append({
                "cg": cg_actual,
                "h": h,
                "u": u,
                "runtime": runtime,
                "error": error,
                "nt": nt,
                "dt": dt
            })

    return results