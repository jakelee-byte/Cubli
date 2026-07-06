#!/usr/bin/env python3
"""
reaction_wheel_pendulum.py

A 2-D simulation of a reaction-wheel inverted pendulum -- the core principle
behind the Cubli.  A rigid pole is hinged at the bottom (a pin joint on the
ground) with a flywheel mounted at the top.  Left to itself the pole topples,
because balancing on a point is unstable.  A motor spins the flywheel; by
*accelerating* the wheel the motor feels a reaction torque (Newton's third law)
that a PID loop uses to push the pole back upright.

The balance controller is a PID loop on the tilt angle:

        u = Kp*theta + Ki * integral(theta) dt + Kd*theta_dot   (+ wheel bleed)

with the set-point being upright (theta = 0).  A small extra "wheel bleed" term
gently drives the flywheel speed back toward zero so it does not run away -- you
can turn it to 0 with its slider to see the wheel saturate.

Everything is tweakable live with on-screen sliders: pole length, flywheel mass
and radius (=> its moment of inertia), motor torque limit, and all the PID gains.

Controls (while the window is focused):
    * Left / Right arrow  : nudge (poke) the pole that direction
    * Mouse click on plot : poke the pole toward where you clicked
    * Sliders             : change physics + PID gains in real time
    * Reset button / R    : reset to upright, wheel stopped, integral cleared
    * Q / Esc             : quit

Run:
    python reaction_wheel_pendulum.py            # interactive window
    python reaction_wheel_pendulum.py --test     # headless self-check (no window)

------------------------------------------------------------------------------
Physics (angles in radians, theta measured from the upward vertical)
------------------------------------------------------------------------------
State:
    theta      pole angle from vertical  (0 = balanced upright)
    theta_dot  pole angular velocity
    wheel_w    flywheel absolute angular velocity

Equations of motion (u = motor torque applied to the wheel):
    I_b * theta_ddot = beta * sin(theta) - u
    wheel_wdot       = u / I_w
where
    I_b  = I_pole_about_pivot + m_wheel * L^2     (body inertia about the pivot)
    I_w  = 0.5 * m_wheel * r_wheel^2              (flywheel spin inertia)
    beta = (m_pole * l_com + m_wheel * L) * g     (gravity "toppling" coefficient)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Physical parameters  (SI units: kg, m, s, N*m)
# ---------------------------------------------------------------------------
@dataclass
class Params:
    g: float = 9.81            # gravity

    # Pole (a uniform rod, hinged at the bottom)
    L: float = 0.50           # length, pivot -> flywheel hub (m)
    m_pole: float = 0.30      # mass (kg)

    # Flywheel (a solid disk on the end of the pole)
    m_wheel: float = 0.30     # mass (kg)
    r_wheel: float = 0.09     # radius (m)

    # Motor limit
    u_max: float = 8.0        # maximum |torque| the motor can deliver (N*m)

    # Derived quantities (recomputed by refresh())
    l_com: float = field(init=False)    # pivot -> pole centre of mass
    I_pole: float = field(init=False)   # rod inertia about the pivot
    I_w: float = field(init=False)      # flywheel spin inertia
    I_b: float = field(init=False)      # body inertia about the pivot
    beta: float = field(init=False)     # gravity toppling coefficient

    def __post_init__(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        """Recompute every derived inertia -- call after changing L/mass/radius."""
        self.l_com = 0.5 * self.L
        self.I_pole = (1.0 / 3.0) * self.m_pole * self.L ** 2
        self.I_w = 0.5 * self.m_wheel * self.r_wheel ** 2
        self.I_b = self.I_pole + self.m_wheel * self.L ** 2
        self.beta = (self.m_pole * self.l_com + self.m_wheel * self.L) * self.g


# ---------------------------------------------------------------------------
# PID gains
# ---------------------------------------------------------------------------
@dataclass
class Gains:
    Kp: float = 30.0    # proportional  (restoring "spring" against tilt)
    Ki: float = 15.0    # integral      (kills steady lean / bias)
    Kd: float = 3.5     # derivative    (damping on tilt rate)
    Kw: float = 0.03    # wheel-speed bleed (momentum management; 0 = pure PID)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
class Simulation:
    def __init__(self, params: Params | None = None, gains: Gains | None = None,
                 control_enabled: bool = True):
        self.p = params or Params()
        self.g = gains or Gains()
        self.control_enabled = control_enabled

        # State
        self.theta = 0.0          # rad from vertical
        self.theta_dot = 0.0      # rad/s
        self.wheel_w = 0.0        # rad/s (absolute flywheel speed)
        self.wheel_angle = 0.0    # rad, for drawing the spin
        self.integral = 0.0       # integral of tilt error (PID I-term memory)
        self.u = 0.0              # last commanded torque (N*m)
        self.t = 0.0

    # -- PID control ----------------------------------------------------
    def _control(self, dt: float) -> float:
        """PID loop on tilt angle (set-point = upright).  Advances the I-term."""
        if not self.control_enabled:
            return 0.0
        g, p = self.g, self.p

        # Integrate the tilt error, with anti-windup clamping so the stored
        # integral can never demand more than the motor can deliver.
        self.integral += self.theta * dt
        if g.Ki > 1e-9:
            lim = p.u_max / g.Ki
            self.integral = float(np.clip(self.integral, -lim, lim))

        u = (g.Kp * self.theta
             + g.Ki * self.integral
             + g.Kd * self.theta_dot
             + g.Kw * self.wheel_w)
        return float(np.clip(u, -p.u_max, p.u_max))

    # -- dynamics -------------------------------------------------------
    def step(self, dt: float) -> None:
        """Advance one physics step with semi-implicit (symplectic) Euler."""
        p = self.p
        self.u = self._control(dt)

        theta_ddot = (p.beta * np.sin(self.theta) - self.u) / p.I_b
        wheel_wdot = self.u / p.I_w

        # velocities first, then positions -> better energy behaviour
        self.theta_dot += theta_ddot * dt
        self.wheel_w += wheel_wdot * dt
        self.theta += self.theta_dot * dt
        self.wheel_angle += self.wheel_w * dt
        self.t += dt

    def advance(self, dt_frame: float, substeps: int = 40) -> None:
        h = dt_frame / substeps
        for _ in range(substeps):
            self.step(h)

    # -- interaction ----------------------------------------------------
    def nudge(self, delta_omega: float) -> None:
        """Poke the pole: instantaneously change its angular velocity."""
        self.theta_dot += delta_omega

    def reset(self) -> None:
        self.theta = self.theta_dot = self.wheel_w = self.wheel_angle = 0.0
        self.integral = 0.0
        self.u = 0.0
        self.t = 0.0

    # -- convenience ----------------------------------------------------
    @property
    def fallen(self) -> bool:
        return abs(self.theta) > np.radians(80)

    def tip_position(self):
        """(x, y) of the flywheel hub."""
        return self.p.L * np.sin(self.theta), self.p.L * np.cos(self.theta)


# ---------------------------------------------------------------------------
# Visualisation + interactive controls
# ---------------------------------------------------------------------------
def run_gui() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle
    from matplotlib.widgets import Button, Slider

    sim = Simulation()
    p, g = sim.p, sim.g

    NUDGE = 1.3               # rad/s velocity impulse per poke
    FRAME_DT = 0.02           # seconds of sim time per rendered frame (50 fps)

    fig = plt.figure(figsize=(11, 7))
    fig.canvas.manager.set_window_title("Reaction-Wheel Pendulum (Cubli 2-D)")

    ax = fig.add_axes([0.05, 0.08, 0.55, 0.88])
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title("Reaction-Wheel Pendulum -- PID balance", fontsize=13, weight="bold")

    # Ground + pivot
    ax.axhline(0.0, color="0.4", lw=2, zorder=1)
    ax.plot([0], [0], marker="^", ms=12, color="0.3", zorder=3)

    (pole_line,) = ax.plot([], [], lw=5, color="#2a6f97",
                           solid_capstyle="round", zorder=4)
    wheel = Circle((0, p.L), p.r_wheel, fill=True, fc="#e0e0e0",
                   ec="#c1121f", lw=2.5, zorder=5)
    ax.add_patch(wheel)
    (spoke1,) = ax.plot([], [], color="#c1121f", lw=2.5, zorder=6)
    (spoke2,) = ax.plot([], [], color="#c1121f", lw=2.5, zorder=6)

    hud = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
                  family="monospace", fontsize=9,
                  bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))

    def rescale_axes():
        span = p.L + p.r_wheel + 0.12
        ax.set_xlim(-span, span)
        ax.set_ylim(-0.18, p.L + p.r_wheel + 0.15)

    rescale_axes()

    # -- sliders --------------------------------------------------------
    # (label, min, max, get-default, is_physical)
    slider_defs = [
        ("pole length L (m)",   0.20, 0.80, p.L,       True),
        ("flywheel mass (kg)",  0.05, 1.00, p.m_wheel, True),
        ("flywheel radius (m)", 0.03, 0.15, p.r_wheel, True),
        ("motor torque max",    1.00, 20.0, p.u_max,   True),
        ("Kp  proportional",    0.0,  80.0, g.Kp,      False),
        ("Ki  integral",        0.0,  80.0, g.Ki,      False),
        ("Kd  derivative",      0.0,  15.0, g.Kd,      False),
        ("Kw  wheel bleed",     0.0,  0.20, g.Kw,      False),
    ]
    fig.text(0.72, 0.935, "PHYSICS", fontsize=10, weight="bold", color="#2a6f97")

    def on_physics(_=None):
        p.L = sliders["pole length L (m)"].val
        p.m_wheel = sliders["flywheel mass (kg)"].val
        p.r_wheel = sliders["flywheel radius (m)"].val
        p.u_max = sliders["motor torque max"].val
        p.refresh()
        wheel.set_radius(p.r_wheel)
        rescale_axes()

    def on_gains(_=None):
        g.Kp = sliders["Kp  proportional"].val
        g.Ki = sliders["Ki  integral"].val
        g.Kd = sliders["Kd  derivative"].val
        g.Kw = sliders["Kw  wheel bleed"].val

    sliders = {}
    y = 0.90
    for label, lo, hi, val, is_phys in slider_defs:
        sax = fig.add_axes([0.72, y, 0.24, 0.025])
        s = Slider(sax, label, lo, hi, valinit=val)
        s.label.set_fontsize(8)
        s.on_changed(on_physics if is_phys else on_gains)
        sliders[label] = s
        y -= 0.052
        if label.startswith("motor"):
            fig.text(0.72, y - 0.006, "PID GAINS", fontsize=10,
                     weight="bold", color="#c1121f")
            y -= 0.040  # gap + room for the label before the PID group

    # -- buttons --------------------------------------------------------
    def make_button(x, label, cb):
        b = Button(fig.add_axes([x, 0.03, 0.11, 0.05]), label)
        b.on_clicked(cb)
        return b

    b_left = make_button(0.72, "Nudge <", lambda e: sim.nudge(+NUDGE))
    b_right = make_button(0.85, "Nudge >", lambda e: sim.nudge(-NUDGE))
    b_reset = Button(fig.add_axes([0.72, 0.10, 0.24, 0.045]), "Reset")
    b_reset.on_clicked(lambda e: sim.reset())
    fig._widgets = (b_left, b_right, b_reset)  # keep refs alive
    fig._sliders = sliders                     # keep refs alive (+ testable)
    fig.text(0.72, 0.005, "arrows / click plot also poke it",
             fontsize=8, color="0.4")

    # -- draw -----------------------------------------------------------
    def draw():
        tx, ty = sim.tip_position()
        pole_line.set_data([0, tx], [0, ty])
        wheel.center = (tx, ty)
        a = sim.wheel_angle
        for spoke, off in ((spoke1, 0.0), (spoke2, np.pi / 2)):
            dx = p.r_wheel * np.cos(a + off)
            dy = p.r_wheel * np.sin(a + off)
            spoke.set_data([tx - dx, tx + dx], [ty - dy, ty + dy])

        rpm = sim.wheel_w * 60.0 / (2.0 * np.pi)
        status = "FALLEN - press Reset" if sim.fallen else "balancing"
        hud.set_text(
            f"time      {sim.t:6.1f} s\n"
            f"angle     {np.degrees(sim.theta):+6.1f} deg\n"
            f"rate      {np.degrees(sim.theta_dot):+6.0f} deg/s\n"
            f"wheel     {rpm:+7.0f} rpm\n"
            f"torque    {sim.u:+5.2f} / {p.u_max:.0f} N*m\n"
            f"I_wheel   {p.I_w * 1e3:6.2f} g*m^2\n"
            f"status    {status}"
        )
        wheel.set_edgecolor("#c1121f" if not sim.fallen else "0.6")

    def update(_frame):
        sim.advance(FRAME_DT)
        draw()
        return ()

    # -- input handlers -------------------------------------------------
    def on_key(event):
        if event.key == "left":
            sim.nudge(+NUDGE)
        elif event.key == "right":
            sim.nudge(-NUDGE)
        elif event.key in ("r", "R"):
            sim.reset()
        elif event.key in ("q", "Q", "escape"):
            plt.close(fig)

    def on_click(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        tx, _ = sim.tip_position()
        direction = np.sign(event.xdata - tx) or 1.0
        strength = min(1.0, abs(event.xdata - tx) / max(p.L, 1e-6))
        sim.nudge(direction * NUDGE * (0.4 + strength))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)

    anim = FuncAnimation(fig, update, interval=FRAME_DT * 1000,
                         blit=False, cache_frame_data=False)
    fig._anim = anim  # keep a reference alive
    plt.show()


# ---------------------------------------------------------------------------
# Headless self-test
# ---------------------------------------------------------------------------
def _closed_loop_eigs(p: Params, g: Gains) -> np.ndarray:
    """Eigenvalues of the linearised PID loop, states [theta, theta_dot, wheel_w, I]."""
    A = np.array([
        [0.0,                    1.0,          0.0,          0.0],
        [(p.beta - g.Kp) / p.I_b, -g.Kd / p.I_b, -g.Kw / p.I_b, -g.Ki / p.I_b],
        [g.Kp / p.I_w,            g.Kd / p.I_w,  g.Kw / p.I_w,  g.Ki / p.I_w],
        [1.0,                     0.0,          0.0,          0.0],
    ])
    return np.linalg.eigvals(A)


def run_test() -> int:
    """Verify the PID loop catches a lean and recovers from a poke."""
    p, g = Params(), Gains()
    sim = Simulation(p, g)

    eig = _closed_loop_eigs(p, g)
    print("closed-loop eigenvalues:", np.round(eig, 3))
    assert np.all(eig.real < 0), "PID gains are NOT stabilising!"

    sim.theta = np.radians(10.0)          # start leaned 10 deg
    dt = 0.0005
    for _ in range(int(6.0 / dt)):
        sim.step(dt)
    settled = np.degrees(abs(sim.theta))
    print(f"after 6 s from 10 deg lean : angle = {settled:.3f} deg, "
          f"wheel = {sim.wheel_w * 60 / (2 * np.pi):.0f} rpm")
    assert settled < 1.0, "did not settle upright"

    sim.nudge(1.3)                         # a firm poke
    for _ in range(int(6.0 / dt)):
        sim.step(dt)
    recovered = np.degrees(abs(sim.theta))
    print(f"6 s after a 1.3 rad/s poke : angle = {recovered:.3f} deg, "
          f"wheel = {sim.wheel_w * 60 / (2 * np.pi):.0f} rpm")
    assert recovered < 1.0, "did not recover from the poke"

    print("\nSELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true",
                    help="run a headless self-check instead of the window")
    args = ap.parse_args()
    if args.test:
        return run_test()
    run_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
