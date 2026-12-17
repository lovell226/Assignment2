# Numerical schemes for solving the advection equation
# Authors: Becks Lovell <r.lovell@pgr.reading.ac.uk>

import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
import scipy as scipy
from scipy.linalg import lu_factor, lu_solve



#Initialconditions
def initial_conditions(x, L, dx, staggered=False):

    def profile(x):
        return np.where(
            (x >= L/3) & (x <= 2*L/3),
            0.5*(1 - np.cos(6*np.pi*(x-L/3)/L)),
            0.
        )

    h = profile(x)

    if staggered:
        xu = (x + dx/2) % L
    else:
        xu = x

    u = profile(xu)

    return h, u

#belive it is the same up to here
#now need to change the matrix

def crank_nicolson_step(h, u, g, H, dx, dt, alpha, M):

    # Explicit part of velocity
    up = u - (1-alpha)*dt*g/dx * (
        np.roll(h, -1) - h
    )

    # RHS of matrix equation
    hp = h - dt*H/dx * (
        (1-alpha)*(u - np.roll(u, 1))
        + alpha*(up - np.roll(up, 1))
    )

    # Update height
    h_new = lu_solve(M, hp)

    # Back substitution to update velocity
    u_new = up - alpha*dt*g/dx * (
        np.roll(h_new, -1) - h_new
    )

    return h_new, u_new

def crank_nicolson_matrix(nx, g, H, dx, dt, alpha):

    c = np.sqrt(g*H)*dt/dx

    M = (1 + 2*alpha**2*c**2)*np.eye(nx) \
        - alpha**2*c**2*np.eye(nx, k=1) \
        - alpha**2*c**2*np.eye(nx, k=-1)

    # Periodic boundaries
    M[0, -1] = -alpha**2*c**2
    M[-1, 0] = -alpha**2*c**2

    return M


def colocated_step(h, u, g, H, dx, dt):

    h_new = h - H*dt/(2*dx) * (
        np.roll(u, -1) - np.roll(u, 1)
    )

    u_new = u - g*dt/(2*dx) * (
        np.roll(h_new, -1) - np.roll(h_new, 1)
    )

    return h_new, u_new


def staggered_step(h, u, g, H, dx, dt):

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

    h = h0.copy()
    u = u0.copy()

    for it in range(nt):
        h, u = step_function(h, u, **kwargs)

    return h, u

