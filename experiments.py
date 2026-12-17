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
    """
    Sets up the spatial and temporal discretisation for a simulation
    of the linearised 1D shallow-water equations on a periodic domain.

    The time step is adjusted to ensure the simulation reaches the
    specified end time exactly.

    Parameters:
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        L (float): Length of the periodic domain.
        nx (int): Number of spatial grid points.
        cg (float): Desired gravity-wave Courant number.
        endTime (float): Total simulation time.

    Returns:
        x (1darray): Array of spatial grid positions.
        dx (float): Spatial grid spacing.
        dt (float): Adjusted time step size.
        nt (int): Number of time steps.
        cg_actual (float): Actual Courant number after adjusting dt.
    """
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



def get_initial_conditions(x, L, dx, scheme, mode="pulse"):
    """
    Defines the initial height and velocity for a numerical experiment.

    The pulse mode uses a smooth cosine profile, while the computational
    mode uses an alternating height perturbation with zero velocity.
    Velocity is evaluated on a staggered grid unless the co-located
    scheme is selected.

    Parameters:
        x (1darray): Array of spatial grid positions.
        L (float): Length of the periodic domain.
        dx (float): Spatial grid spacing.
        scheme (str): Numerical scheme being used.
        mode (str): Initial condition type, either "pulse" or
                    "computational". Default is "pulse".

    Returns:
        h0 (1darray): Initial height perturbation.
        u0 (1darray): Initial velocity.
    """
    staggered = scheme != "colocated"

    if mode == "pulse":
        # use smooth cosine funciton
        h0, u0 = initial_conditions(
            x, L, dx, staggered=staggered
        )

    elif mode == "computational":

        nx = len(x)
        # need an even number of grid points for the alternating mode
        if nx % 2 != 0:
            raise ValueError(
                "Computational mode requires an even nx"
            )
        # Set alternating height perturbations and zero initial velocity
        h0 = (-1.0)**np.arange(nx)
        u0 = np.zeros(nx)

    else:
        raise ValueError("Unknown initial condition")

    return h0, u0


# --------------------------------------------------
# 3. Run a single numerical scheme
# --------------------------------------------------

def run_scheme(scheme, h0, u0, g, H, dx, dt, nt, alpha=0.5, repeats=1, batches=1):
    """
    Runs a selected numerical scheme for the linearised 1D shallow-water
    equations and measures its computational runtime.

    Each simulation is repeated within batches to reduce timing noise.
    The mean runtime per simulation is calculated for each batch,
    and the median across batches is returned.

    Parameters:
        scheme (str): Numerical scheme to use ("colocated", "staggered",
                      "CN", or "offcentred").
        h0 (1darray): Initial height perturbation.
        u0 (1darray): Initial velocity.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        dx (float): Spatial grid spacing.
        dt (float): Time step size.
        nt (int): Number of time steps.
        alpha (float): Off-centring parameter for implicit schemes.
                       Default is 0.5 (standard Crank-Nicolson).
        repeats (int): Number of simulations timed within each batch.
        batches (int): Number of independent timing batches.

    Returns:
        h (1darray): Final height perturbation.
        u (1darray): Final velocity.
        median_runtime (float): Median runtime per simulation in seconds.
    """
    # store parameters
    kwargs = dict(g=g, H=H, dx=dx, dt=dt)
    runtimes = []
    for batch in range(batches):
        # this is where runtime timings start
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


def exact_height(x, t, L, g, H):
    """
    Calculates the analytical height solution of the linearised 1D
    shallow-water equations on a periodic domain.

    The initial height and velocity **ve identical cosine profiles.
    The solution is constructed from l**tward- and rightward-propagating
    waves travelling at the gravity**ave speed.

    Parameters:
        x (1darray): Array of spatial gr** positions.
        t (float): Ti** at which to evaluate the solutio**
        L (float): Length of the**eriodic domain.
        g (float)**Gravitational acceleration.
        H (float): Mean fluid depth.

    Returns:
        h_exact (1darray): Analytical height perturbation at time t.
    """
    c = np.sqrt(g*H)

    def profile(x):
        # periodic wrapping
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


def relative_error(h, h_exact):
    """
    Calculates the relative discrete L2 error between the numerical
    and analytical height solutions.

    The error is normalised by the L2 norm of the analytical solution.

    Parameters:
        h (1darray): Numerical height perturbation.
        h_exact (1darray): Analytical height perturbation.

    Returns:
        error (float): Relative L2 error of the numerical solution.
    """
    denominator = np.linalg.norm(h_exact)

    if denominator == 0:
        raise ValueError(
            "Exact solution has zero L2 norm"
        )

    return np.linalg.norm(h - h_exact) / denominator



def run_experiment(
    schemes, courant_numbers,
    g, H, L, nx, endTime,
    mode="pulse", repeats=1, batches=1
):
    """
    Runs numerical experiments for multiple schemes and Courant numbers.

    For each scheme and Courant number, the function sets up the grid,
    initialises the solution, runs the simulation and records its runtime.
    For pulse experiments, the relative L2 error is also calculated
    against the analytical height solution.

    Parameters:
        schemes (dict): Dictionary mapping scheme names to tuples
                        containing the scheme identifier and alpha.
        courant_numbers (iterable): Desired gravity-wave Courant numbers.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        L (float): Length of the periodic domain.
        nx (int): Number of spatial grid points.
        endTime (float): Total simulation time.
        mode (str): Initial condition type ("pulse" or "computational").
                    Default is "pulse".
        repeats (int): Number of simulations per timing batch.
        batches (int): Number of timing batches.

    Returns:
        results (dict): Dictionary containing results for each scheme
                        and Courant number, including final height,
                        velocity, runtime, error, number of time steps,
                        time step size and actual Courant number.
    """
    results = {}
    # loop through each numerical scheme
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