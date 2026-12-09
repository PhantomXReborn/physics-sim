import numpy as np

def euler(state, dt, accel_fn):
    """ state = (pos, vel); accel_fn = f(pos, vel) -> acceleration array."""
    pos, vel = state
    vel += accel_fn(pos, vel) * dt
    pos += vel * dt
    return pos, vel

def verlet(state, dt, accel_fn, prev_acceleration=None):
    """Velocity Verlet. Better energy behavior than Euler.
        Keep prev_accel between calls if you need exactness."""
    pos, vel = state
    a = accel_fn(pos, vel)
    pos += vel * dt + 0.5 * a * dt**2
    new_acc = accel_fn(pos, vel)
    vel += 0.5 * (a + new_acc) * dt
    return pos, vel

def rk4(state, dt, accel_fn):
    """/Forth-order Runge-Kutta. Best for orbits/oscillators."""
    pos, vel = state
    a1 = accel_fn(pos, vel)
    k1v = a1 * dt
    k1x = vel * dt

    a2 = accel_fn(pos + 0.5 * k1x, vel + 0.5 * k1v)
    k2v = a2 * dt
    k2x = (vel + 0.5 * k1v) * dt

    a3 = accel_fn(pos + 0.5 * k2x, vel + 0.5 * k2v)
    k3v = a3 * dt
    k3x = (vel + 0.5 * k2v) * dt

    a4 = accel_fn(pos + k3x, vel + k3v)
    k4v = a4 * dt
    k4x = (vel + k3v) * dt

    pos += (k1x + 2*k2x + 2*k3x + k4x) / 6
    vel += (k1v + 2*k2v + 2*k3v + k4v) / 6

    return pos, vel