# Authors: Becks Lovell <r.lovell@pgr.reading.ac.uk>

import numpy as np
import scipy as scipy
from scipy.linalg import lu_solve



#Initialconditions
def initial_conditions(x, L, dx, staggered=False):
    """
    Defines the initial conditions using a smooth cosine profile.
    If staggered=True, u is evaluated at points shifted by half a grid spacing.
    Otherwise, h and u are evaluated at the same grid points.

    Parameters:
        x (1darray): Array of grid positions.
        L (float): Length of the periodic domain.
        dx (float): Spatial grid spacing.
        staggered (bool): Whether to use a staggered grid.

    Returns:
        h (1darray): Initial height perturbation at the h grid points.
        u (1darray): Initial velocity at the u grid points.
    """
    # to define the cosine profile for the middle third of domain
    def profile(x):
        return np.where(
            (x >= L/3) & (x <= 2*L/3),
            0.5*(1 - np.cos(6*np.pi*(x-L/3)/L)),
            0.
        )

    h = profile(x)

    if staggered:
         # shift by half a grid spacing with periodic wrapping for staggered
        xu = (x + dx/2) % L 
    else:
        # use same grid spaceing as h
        xu = x

    u = profile(xu)

    return h, u


def crank_nicolson_step(h, u, g, H, dx, dt, alpha, M):
    """
    Evolves the linearised 1D shallow-water equations by one time step
    using an off-centred Crank-Nicolson scheme.

    Height is updated using an implicit matrix solve followed by back 
    substitution for velocity.

    Parameters:
        h (1darray): Height perturbation at the current time step.
        u (1darray): Velocity at the current time step.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        dx (float): Spatial grid spacing.
        dt (float): Time step size.
        alpha (float): Off-centring parameter (0.5 for standard
                       Crank-Nicolson, >0.5 for off-centred).
        M (tuple): LU factorisation of the matrix used in the
                   implicit height update.

    Returns:
        h_new and u_new (1darray's): Updated height perturbation and velocity.
    """
    # explicit part of velocity
    up = u - (1-alpha)*dt*g/dx * (
        np.roll(h, -1) - h
    )

    # RHS of matrix equation
    hp = h - dt*H/dx * (
        (1-alpha)*(u - np.roll(u, 1))
        + alpha*(up - np.roll(up, 1))
    )

    h_new = lu_solve(M, hp)

    # use back substitution to update velocity
    u_new = up - alpha*dt*g/dx * (
        np.roll(h_new, -1) - h_new
    )

    return h_new, u_new

def crank_nicolson_matrix(nx, g, H, dx, dt, alpha):
    """
    Constructs the matrix for the implicit height update in the
    Crank-Nicolson scheme.

    The matrix is tridiagonal with additional corner entries
    to account for periodic boundary conditions.

    Returns:
        M (2darray): Matrix used in the implicit height update.
    """
    # gravity-wave courant number
    c = np.sqrt(g*H)*dt/dx
    # this constructs the tridiagonal matrix
    M = (1 + 2*alpha**2*c**2)*np.eye(nx) \
        - alpha**2*c**2*np.eye(nx, k=1) \
        - alpha**2*c**2*np.eye(nx, k=-1)

    # for periodic boundaries
    M[0, -1] = -alpha**2*c**2
    M[-1, 0] = -alpha**2*c**2

    return M


def colocated_step(h, u, g, H, dx, dt):
    """
    Advances the linearised 1D shallow-water equations by one time step
    using an explicit scheme on a co-located grid.

    Height and velocity are defined at the same grid points.
    Centred spatial differences are used, with height updated first
    and the new height used to update velocity.

    Parameters:
        h (1darray): Height perturbation at the current time step.
        u (1darray): Velocity at the current time step.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        dx (float): Spatial grid spacing.
        dt (float): Time step size.

    Returns:
        h_new (1darray): Updated height perturbation.
        u_new (1darray): Updated velocity.
    """
    h_new = h - H*dt/(2*dx) * (
        np.roll(u, -1) - np.roll(u, 1)
    )

    u_new = u - g*dt/(2*dx) * (
        np.roll(h_new, -1) - np.roll(h_new, 1)
    )

    return h_new, u_new


def staggered_step(h, u, g, H, dx, dt):
    """
    Advances the linearised 1D shallow-water equations by one time step
    using an explicit scheme on a staggered C-grid.

    Height and velocity are defined at points separated by half a grid
    spacing. Height is updated first, followed by velocity using the
    updated height.

    Parameters:
        h (1darray): Height perturbation at the current time step.
        u (1darray): Velocity at the current time step.
        g (float): Gravitational acceleration.
        H (float): Mean fluid depth.
        dx (float): Spatial grid spacing.
        dt (float): Time step size.

    Returns:
        h_new (1darray): Updated height perturbation.
        u_new (1darray): Updated velocity.
    """
    # Update height
    h_new = h - H*dt/dx * (
        u - np.roll(u, 1)
    )

    # Update velocity using new height
    u_new = u - g*dt/dx * (
        np.roll(h_new, -1) - h_new
    )

    return h_new, u_new


def run_simulation(step_function, h0, u0, nt, **kwargs):
    """
    Runs a numerical simulation of the linearised 1D shallow-water
    equations for a specified number of time steps.

    The chosen numerical scheme is applied repeatedly to update
    height and velocity. Copies of the initial conditions are used
    so that the original arrays remain unchanged.

    Parameters:
        step_function (function): Numerical scheme used to advance
                                  the solution by one time step.
        h0 (1darray): Initial height perturbation.
        u0 (1darray): Initial velocity.
        nt (int): Number of time steps.
        **kwargs: Additional parameters required by the chosen
                  numerical scheme.

    Returns:
        h (1darray): Height perturbation after nt time steps.
        u (1darray): Velocity after nt time steps.
    """
    h = h0.copy()
    u = u0.copy()

    for it in range(nt):
        h, u = step_function(h, u, **kwargs)

    return h, u

