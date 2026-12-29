# mpc-qp-cpp

Model predictive control in C++17 with no libraries: a solver for quadratic programs (the alternating direction
method of multipliers, as in OSQP), a linear predictive controller built on it, and experiments on a pole balanced
on a cart that show what planning inside limits buys over a regulator whose command is simply clipped, and what it
costs in computing time.

A cart with a pole starts 2 cm from the left end of its track and is told to move right. To go right it must first
back up, to tip the pole the way it is about to go. The clipped regulator backs 13.5 cm off the end of the track;
the predictive controller, which knows where the track ends, never leaves it and arrives 0.46 s later. With a more
eager tuning the regulator drops the pole and the predictive controller still arrives. Planning 40 steps ahead is a
problem of 41 unknowns and 121 constraints that is solved in a median of 56 microseconds and at worst 1.4
milliseconds, inside a control period of 20. Two things did not come free, and are measured too: scaling the
constraint rows is what makes the solver dependable, and planning 80 steps ahead needs a solution so exact that its
worst step takes longer than the control period.

## Results

![Cart position and force for both controllers on the move from the end of the track; the largest lean each
controller saves; and time per control step against steps planned ahead](docs/overview.png)

The plant is the full nonlinear cart and pole (1 kg cart, 0.1 kg pole of 1 m, no friction), stepped every 20 ms. The
force is limited to 10 N and the track runs from -0.6 m to 0.6 m. Both controllers use the same model, linearised
about upright, and the same weights.

**A move that starts next to the end of the track.** From 2 cm inside the left end to 0.4 m:

| Weight on position | Controller | Furthest left | Off the track by | Arrives after | Pole kept up |
|---|---|---|---|---|---|
| 10 | Regulator, force clipped | -0.735 m | 13.5 cm | 1.92 s | yes |
| 10 | Predictive, knows the track | -0.600 m | 0.0 cm | 2.38 s | yes |
| 100 | Regulator, force clipped | -0.920 m | 32.0 cm | never | no |
| 100 | Predictive, knows the track | -0.600 m | 0.0 cm | 2.52 s | yes |

**How far the pole may lean and still be saved,** from rest in the middle of the track, in quarter degrees:

| Controller | Pole saved | Pole saved and cart kept on the track |
|---|---|---|
| Regulator, force clipped | 21.00° | 18.25° |
| Predictive, 10 steps ahead | 23.00° | 18.25° |
| Predictive, 20 steps ahead | 26.00° | 18.25° |
| Predictive, 40 steps ahead | 26.00° | 18.25° |
| Predictive, 10 steps ahead, knows the track | 20.00° | 18.50° |
| Predictive, 20 steps ahead, knows the track | 20.00° | 20.00° |
| Predictive, 40 steps ahead, knows the track | 20.00° | 20.00° |
| Predictive, 80 steps ahead, knows the track, tolerance 1e-4 | 7.25° | 7.25° |
| Predictive, 80 steps ahead, knows the track, tolerance 1e-6 | 20.00° | 19.75° |

**The solver with one part changed at a time,** on the move above (40 steps ahead, 300 control steps):

| Solver | Iterations a step: median | 99 in 100 within | Worst | Steps solved |
|---|---|---|---|---|
| As built | 10 | 120 | 180 | 300 of 300 |
| Constraint rows not scaled | 10 | 4,000 | 4,000 | 296 of 300 |
| Weight fixed, not adapted | 10 | 110 | 180 | 300 of 300 |
| Started from nothing every step | 60 | 170 | 190 | 300 of 300 |
| Tolerance 1e-6 in place of 1e-4 | 20 | 970 | 1,630 | 300 of 300 |

**Time per control step,** starting each step from the last plan, on one laptop core:

| Steps ahead | Unknowns | Constraints | Median | 99 in 100 within | Worst | Set-up, once |
|---|---|---|---|---|---|---|
| 10 | 11 | 31 | 8 µs | 63 µs | 283 µs | 0.02 ms |
| 20 | 21 | 61 | 19 µs | 328 µs | 677 µs | 0.04 ms |
| 40 | 41 | 121 | 56 µs | 580 µs | 1,395 µs | 0.12 ms |
| 80 (tolerance 1e-6) | 81 | 241 | 450 µs | 36,566 µs | 88,788 µs | 0.58 ms |

- **Knowing a limit is different from being clipped by it.** The regulator computes a command as if nothing were in
  the way, and what happens next is whatever the clipping and the track allow. The predictive controller holds the
  cart at the end of the track for 0.6 s while the pole tips, using a fraction of the force, and then goes.
- **It also makes eager tunings safe.** With ten times the weight on position the clipped regulator asks for more
  force than exists, and the pole falls. The predictive controller plans with the force it has.
- **The same on a simpler plant.** A mass is sent 1 m to a point 2 cm from a wall, with weights that care about
  position only. The clipped regulator peaks at 1.119 m, 9.9 cm through the wall, and settles after 3.3 s. The
  predictive controller peaks at 1.020 m, the wall itself, and settles after 2.2 s.
- **Where it buys little.** Knowing the force limit saves a lean of 26° where the regulator saves 21°, and knowing
  the track saves 20° on the track where the regulator saves 18.25°. At those leans the limit is the plant: there
  is only so much force and so much track, and the model is a linear one that is right near upright.
- **Scaling the constraint rows is not optional.** The rows that predict the cart's position many steps ahead are
  much smaller than the rows that bound the force. Left as they are, 4 control steps of 300 run out of iterations.
  Scaled to unit size, the worst step takes 180 iterations.
- **Starting from the last plan** cuts the median from 60 iterations to 10. It does not help the worst step, which
  is the one where the limits that bind have just changed.
- **Further ahead is not simply better.** The pole is unstable, so its predicted states grow with the horizon:
  the largest entry of the prediction matrix is 0.34 for 40 steps and 8.1 for 80. At 80 steps a solution good to
  1e-4 is no longer good enough, and the cart wobbles and never settles from a lean of 7.5°. Solved to 1e-6 it
  behaves, but the worst step then takes 89 ms, more than four control periods.

## How it works

1. **The solver** ([`include/mpc/qp.hpp`](include/mpc/qp.hpp)) minimises `1/2 x'Px + q'x` subject to
   `l <= Ax <= u`. It keeps a copy `z` of `Ax` and a price `y` for their disagreement, and repeats three steps: solve
   one linear system for `x`, clamp `z` into its bounds, update `y` (Stellato et al., 2020). The system's matrix,
   `P + sigma I + rho A'A`, does not depend on `q`, `l` or `u`, so it is factorised once (Cholesky) and each
   iteration is two triangular solves. Constraint rows are scaled to unit size; `rho` is rebalanced when one
   residual is far larger than the other, which costs a new factorisation; rows that are equalities get a heavier
   weight; and a growing price with no way out is reported as constraints that cannot all hold.
2. **The controller** ([`include/mpc/mpc.hpp`](include/mpc/mpc.hpp)). The states are eliminated: every future state
   is a fixed matrix times the current state plus another times the planned commands, so the unknowns are the
   commands alone and `P` and `A` never change. Each control step only fills in `q` and the bounds, starts from the
   last plan moved one step on, and takes the first command. The cost at the end of the horizon is the regulator's
   own cost-to-go, so that with no limit active the plan is exactly the regulator, which a test checks.
3. **Limits on states are soft.** One extra unknown says how far the plan leaves the state limits, at a very heavy
   price. If the cart is ever pushed past the end of the track the problem still has an answer, which a hard limit
   would not give.
4. **The regulator** it is compared with is the infinite-horizon linear-quadratic one, from iterating the Riccati
   recursion until it settles.
5. **The plant** ([`include/mpc/systems.hpp`](include/mpc/systems.hpp)) is integrated with fourth-order Runge-Kutta.
   The controllers' model is its slope at upright, taken by small differences and sampled exactly with a matrix
   exponential.
6. **Matrices** ([`include/mpc/matrix.hpp`](include/mpc/matrix.hpp)): a dense row-major array, Cholesky, Gaussian
   elimination and the matrix exponential. The problems here have at most 81 unknowns.

In your own code:

```cpp
#include "mpc/mpc.hpp"

mpc::MpcProblem problem;
problem.system = mpc::discretise(a, b, 0.02);              // dx/dt = a x + b u, sampled every 20 ms
problem.q = q; problem.r = r;
problem.terminal = mpc::dlqr(problem.system, q, r).cost;
problem.horizon = 40;
problem.u_min = {-10.0}; problem.u_max = {10.0};
problem.x_min = {-0.6, -mpc::kInfinity, -mpc::kInfinity, -mpc::kInfinity};
problem.x_max = {0.6, mpc::kInfinity, mpc::kInfinity, mpc::kInfinity};

mpc::Mpc controller(problem);                               // factorises once
mpc::Mpc::Step step = controller.control(state, reference); // every control period; step.u is the command
```

## Limits

- **A linear model of a nonlinear plant.** The plans are right near upright and optimistic far from it.
- **Dense matrices with the states eliminated.** That is the right form for a few dozen steps of a small system.
  For long horizons, and above all for unstable plants, it becomes badly conditioned, as the 80-step rows show; a
  sparse form that keeps the states, or planning round a stabilising feedback, is the usual cure and is not here.
- **Simulation only,** with the state known exactly: no sensor noise, no estimator, no delay between measuring and
  acting.
- **Timings are from one laptop under an ordinary operating system,** not a real-time one. The iteration counts
  are the same everywhere; the microseconds are not.
- **No guarantee of stability or of meeting the limits.** The soft limits were never exceeded in these runs, which
  is an observation and not a proof.

## Run it

A C++17 compiler and `make`. Nothing else for the tests and the experiments.

```bash
make test        # 26 tests
make sanitize    # the same tests under AddressSanitizer and UndefinedBehaviorSanitizer
make study       # the experiments above: writes results/study.json and results/traces.csv, about 10 seconds
make bench       # the timing table: writes results/bench.json
python3 scripts/plot.py   # the figure; needs matplotlib
```

## Tests

26 tests. Matrices: products and transposes; Cholesky solving and refusing an indefinite matrix; elimination with
row exchanges; the matrix exponential on cases with known answers. The solver: the unconstrained minimum; clamping
of separate unknowns and the prices of their bounds; equalities against solving the optimality system directly; the
optimality conditions on 40 random problems; no better feasible point near the answer; a linear cost going to a
corner; a warm start being quick; constraints that cannot all hold; running out of iterations; fixed and adapted
weights agreeing. Models: sampling a double integrator exactly; the regulator satisfying its own equation and
delivering the cost it promises. The controller: predictions matching the model stepped by hand; the plan being the
regulator when no limit is active; commands staying inside their limits; a position limit kept where the regulator
crosses it; a start outside the limits still giving a command; replanning from the last plan. The cart and pole:
energy kept in free motion; upright being an equilibrium that does not last; the linear model matching small
motions; and the pole balanced within the limits.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The solver follows Stellato, Banjac, Goulart, Bemporad and Boyd, "OSQP: an operator
splitting solver for quadratic programs" (2020).
