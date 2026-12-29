#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "mpc/matrix.hpp"
#include "mpc/mpc.hpp"
#include "mpc/qp.hpp"
#include "mpc/systems.hpp"

using namespace mpc;

namespace {

Matrix random_matrix(std::mt19937_64& rng, std::size_t rows, std::size_t cols) {
  std::normal_distribution<double> normal;
  Matrix out(rows, cols);
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) out(i, j) = normal(rng);
  }
  return out;
}

Matrix random_positive_definite(std::mt19937_64& rng, std::size_t n) {
  const Matrix half = random_matrix(rng, n, n);
  return half.transpose() * half + 0.1 * Matrix::identity(n);
}

Vector random_vector(std::mt19937_64& rng, std::size_t n) {
  std::normal_distribution<double> normal;
  Vector out(n);
  for (double& value : out) value = normal(rng);
  return out;
}

double largest_difference(const Vector& a, const Vector& b) { return largest(combine(a, -1.0, b)); }

// How far a claimed answer is from satisfying the conditions that define the optimum of a QP.
struct Kkt {
  double stationarity, feasibility, wrong_sign;
};

Kkt kkt(const Matrix& p, const Vector& q, const Matrix& a, const Vector& lower, const Vector& upper, const QpResult& found) {
  const Vector slope = combine(combine(p * found.x, 1.0, q), 1.0, transpose_times(a, found.y));
  const Vector ax = a * found.x;
  Kkt out{largest(slope), 0.0, 0.0};
  for (std::size_t i = 0; i < ax.size(); ++i) {
    out.feasibility = std::max({out.feasibility, lower[i] - ax[i], ax[i] - upper[i]});
    // a multiplier may push down only at an upper bound and up only at a lower bound
    if (found.y[i] > 0) out.wrong_sign = std::max(out.wrong_sign, found.y[i] * (upper[i] - ax[i]));
    if (found.y[i] < 0) out.wrong_sign = std::max(out.wrong_sign, -found.y[i] * (ax[i] - lower[i]));
  }
  return out;
}

MpcProblem double_integrator_problem(std::size_t horizon, double limit, double position_limit = kInfinity) {
  MpcProblem problem;
  problem.system = double_integrator(0.1);
  problem.q = Matrix::diagonal({1.0, 0.1});
  problem.r = Matrix::diagonal({0.1});
  problem.terminal = dlqr(problem.system, problem.q, problem.r).cost;
  problem.horizon = horizon;
  problem.u_min = {-limit};
  problem.u_max = {limit};
  problem.x_min = {-kInfinity, -kInfinity};
  problem.x_max = {position_limit, kInfinity};
  return problem;
}

}  // namespace

// ---------------------------------------------------------------- matrices

TEST(products_and_transposes) {
  const Matrix a = Matrix::of({{1, 2, 3}, {4, 5, 6}}), b = Matrix::of({{1, 0}, {0, 1}, {2, -1}});
  const Matrix ab = a * b;
  CHECK_NEAR(ab(0, 0), 7, 1e-12);
  CHECK_NEAR(ab(0, 1), -1, 1e-12);
  CHECK_NEAR(ab(1, 0), 16, 1e-12);
  CHECK_NEAR(ab(1, 1), -1, 1e-12);
  CHECK_NEAR(largest_difference(a * Vector{1, 1, 1}, {6, 15}), 0, 1e-12);
  CHECK_NEAR(largest_difference(transpose_times(a, {1, 2}), a.transpose() * Vector{1, 2}), 0, 1e-12);
  CHECK_THROWS(a * a);
  CHECK_THROWS(Matrix::of({{1, 2}, {3}}));
}

TEST(cholesky_solves_and_refuses) {
  std::mt19937_64 rng(1);
  for (std::size_t n : {1u, 3u, 12u, 40u}) {
    const Matrix a = random_positive_definite(rng, n);
    const Vector b = random_vector(rng, n);
    const Cholesky factor(a);
    CHECK_NEAR(largest_difference(a * factor.solve(b), b), 0, 1e-9);
    const Matrix again = factor.lower() * factor.lower().transpose();
    double worst = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) worst = std::max(worst, std::abs(again(i, j) - a(i, j)));
    }
    CHECK_NEAR(worst, 0, 1e-9);
  }
  CHECK_THROWS(Cholesky(Matrix::of({{1, 2}, {2, 1}})));  // indefinite
  CHECK_THROWS(Cholesky(Matrix(2, 3)));
}

TEST(elimination_solves_indefinite_systems) {
  std::mt19937_64 rng(2);
  const Matrix a = random_matrix(rng, 9, 9);
  const Vector b = random_vector(rng, 9);
  CHECK_NEAR(largest_difference(a * solve(a, b), b), 0, 1e-9);
  CHECK_NEAR(largest_difference(solve(Matrix::of({{0, 1}, {1, 0}}), {3, 4}), {4, 3}), 0, 1e-12);  // needs a row exchange
  CHECK_THROWS(solve(Matrix::of({{1, 2}, {2, 4}}), {1, 1}));
}

TEST(matrix_exponential) {
  const Matrix zero(3, 3);
  CHECK_NEAR(expm(zero)(1, 1), 1, 1e-15);
  CHECK_NEAR(expm(zero)(0, 1), 0, 1e-15);
  const Matrix shift = expm(Matrix::of({{0, 2.5}, {0, 0}}));  // nilpotent: exactly I + A
  CHECK_NEAR(shift(0, 1), 2.5, 1e-13);
  CHECK_NEAR(shift(0, 0), 1, 1e-13);
  const Matrix turn = expm(Matrix::of({{0, -3.0}, {3.0, 0}}));  // a rotation by 3 radians
  CHECK_NEAR(turn(0, 0), std::cos(3.0), 1e-12);
  CHECK_NEAR(turn(1, 0), std::sin(3.0), 1e-12);
  std::mt19937_64 rng(3);
  const Matrix a = random_matrix(rng, 5, 5);
  const Matrix back = expm(a) * expm(-1.0 * a);
  for (std::size_t i = 0; i < 5; ++i) {
    for (std::size_t j = 0; j < 5; ++j) CHECK_NEAR(back(i, j), i == j ? 1.0 : 0.0, 1e-9);
  }
}

// ---------------------------------------------------------------- the solver

TEST(no_active_constraint_gives_the_unconstrained_minimum) {
  std::mt19937_64 rng(4);
  const Matrix p = random_positive_definite(rng, 6);
  const Vector q = random_vector(rng, 6);
  QpSolver solver(p, Matrix::identity(6));
  const QpResult found = solver.solve(q, Vector(6, -1e3), Vector(6, 1e3));
  CHECK(found.status == QpStatus::solved);
  CHECK_NEAR(largest_difference(found.x, Cholesky(p).solve(combine(Vector(6, 0.0), -1.0, q))), 0, 1e-5);
  CHECK_NEAR(largest(found.y), 0, 1e-5);
}

TEST(separate_unknowns_are_clamped) {
  // minimise sum (x_i - c_i)^2 / 2 within a box: each x_i is c_i brought inside its bounds
  const Vector centre{-3.0, -0.2, 0.4, 2.5}, lower{-1, -1, -1, -1}, upper{1, 1, 1, 1};
  QpSolver solver(Matrix::identity(4), Matrix::identity(4));
  const QpResult found = solver.solve(combine(Vector(4, 0.0), -1.0, centre), lower, upper);
  CHECK(found.status == QpStatus::solved);
  CHECK_NEAR(largest_difference(found.x, {-1.0, -0.2, 0.4, 1.0}), 0, 1e-5);
  CHECK_NEAR(found.y[0], -2.0, 1e-4);  // the bound's price: how fast the cost would fall if it were relaxed
  CHECK_NEAR(found.y[3], 1.5, 1e-4);
  CHECK_NEAR(found.objective, 0.5 * (1 + 0.04 + 0.16 + 1) - (3 + 0.04 + 0.16 + 2.5), 1e-4);
}

TEST(equalities_against_solving_the_optimality_system_directly) {
  std::mt19937_64 rng(5);
  const std::size_t n = 7, m = 3;
  const Matrix p = random_positive_definite(rng, n), a = random_matrix(rng, m, n);
  const Vector q = random_vector(rng, n), b = random_vector(rng, m);
  Matrix system(n + m, n + m);
  Vector right(n + m);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) system(i, j) = p(i, j);
    for (std::size_t j = 0; j < m; ++j) system(i, n + j) = system(n + j, i) = a(j, i);
    right[i] = -q[i];
  }
  for (std::size_t j = 0; j < m; ++j) right[n + j] = b[j];
  const Vector direct = solve(system, right);
  QpSolver solver(p, a);
  const QpResult found = solver.solve(q, b, b);
  CHECK(found.status == QpStatus::solved);
  for (std::size_t i = 0; i < n; ++i) CHECK_NEAR(found.x[i], direct[i], 1e-5);
  for (std::size_t j = 0; j < m; ++j) CHECK_NEAR(found.y[j], direct[n + j], 1e-4);
}

TEST(random_problems_meet_the_optimality_conditions) {
  std::mt19937_64 rng(6);
  std::uniform_real_distribution<double> width(0.1, 2.0);
  for (int trial = 0; trial < 40; ++trial) {
    const std::size_t n = 3 + static_cast<std::size_t>(trial % 10), m = 2 + static_cast<std::size_t>(trial % 13);
    const Matrix p = random_positive_definite(rng, n), a = random_matrix(rng, m, n);
    const Vector q = random_vector(rng, n), inside = a * random_vector(rng, n);  // bounds round a point that exists
    Vector lower(m), upper(m);
    for (std::size_t i = 0; i < m; ++i) {
      lower[i] = inside[i] - width(rng);
      upper[i] = inside[i] + width(rng);
    }
    QpSolver solver(p, a);
    const QpResult found = solver.solve(q, lower, upper);
    CHECK(found.status == QpStatus::solved);
    const Kkt gap = kkt(p, q, a, lower, upper, found);
    CHECK_NEAR(gap.stationarity, 0, 1e-4);
    CHECK(gap.feasibility < 1e-4);
    CHECK_NEAR(gap.wrong_sign, 0, 1e-4);
  }
}

TEST(a_better_point_does_not_exist_nearby) {
  // the answer beats every feasible point reached by small random moves from it
  std::mt19937_64 rng(7);
  const std::size_t n = 5, m = 8;
  const Matrix p = random_positive_definite(rng, n), a = random_matrix(rng, m, n);
  const Vector q = random_vector(rng, n), lower(m, -0.5), upper(m, 0.5);
  QpSolver solver(p, a);
  const QpResult found = solver.solve(q, lower, upper);
  CHECK(found.status == QpStatus::solved);
  int tried = 0;
  for (int k = 0; k < 4000; ++k) {
    const Vector other = combine(found.x, 0.05, random_vector(rng, n));
    const Vector ax = a * other;
    bool feasible = true;
    for (std::size_t i = 0; i < m; ++i) feasible = feasible && ax[i] >= lower[i] && ax[i] <= upper[i];
    if (!feasible) continue;
    ++tried;
    CHECK(0.5 * dot(other, p * other) + dot(q, other) >= found.objective - 1e-6);
  }
  CHECK(tried > 50);
}

TEST(a_linear_cost_goes_to_a_corner) {
  // P = 0: a linear program over a box, which the regularisation lets the same method solve
  QpSolver solver(Matrix(3, 3), Matrix::identity(3));
  const QpResult found = solver.solve({1.0, -2.0, 0.5}, {-1, -1, -1}, {1, 1, 1});
  CHECK(found.status == QpStatus::solved);
  CHECK_NEAR(largest_difference(found.x, {-1.0, 1.0, -1.0}), 0, 1e-4);
}

TEST(starting_from_the_answer_is_quick) {
  std::mt19937_64 rng(8);
  const Matrix p = random_positive_definite(rng, 10), a = random_matrix(rng, 15, 10);
  const Vector q = random_vector(rng, 10), lower(15, -0.3), upper(15, 0.3);
  QpSolver solver(p, a);
  const QpResult cold = solver.solve(q, lower, upper);
  const QpResult warm = solver.solve(q, lower, upper, &cold);
  CHECK(cold.status == QpStatus::solved && warm.status == QpStatus::solved);
  CHECK(warm.iterations <= 10);
  CHECK(cold.iterations > warm.iterations);
  CHECK_NEAR(largest_difference(cold.x, warm.x), 0, 1e-5);
}

TEST(constraints_that_cannot_all_hold_are_reported) {
  // x <= 0 and x >= 1 at once
  QpSolver solver(Matrix::identity(1), Matrix::of({{1.0}, {1.0}}));
  const QpResult found = solver.solve({0.0}, {-kInfinity, 1.0}, {0.0, kInfinity});
  CHECK(found.status == QpStatus::infeasible);
  const QpResult fine = solver.solve({0.0}, {-kInfinity, -1.0}, {0.0, kInfinity});
  CHECK(fine.status == QpStatus::solved);
  CHECK_THROWS(solver.solve({0.0}, {1.0, 0.0}, {0.0, 1.0}));  // a lower bound above its upper bound
  CHECK_THROWS(solver.solve({0.0, 0.0}, {0.0, 0.0}, {1.0, 1.0}));
}

TEST(running_out_of_iterations_is_reported) {
  std::mt19937_64 rng(9);
  QpSettings settings;
  settings.max_iterations = 3;
  QpSolver solver(random_positive_definite(rng, 8), random_matrix(rng, 12, 8), settings);
  const QpResult found = solver.solve(random_vector(rng, 8), Vector(12, -0.1), Vector(12, 0.1));
  CHECK(found.status == QpStatus::max_iterations);
  CHECK(found.iterations == 3);
}

TEST(fixed_and_adaptive_weights_agree) {
  std::mt19937_64 rng(10);
  const Matrix p = 100.0 * random_positive_definite(rng, 6), a = random_matrix(rng, 9, 6);  // badly scaled on purpose
  const Vector q = random_vector(rng, 6), lower(9, -0.01), upper(9, 0.01);
  QpSettings fixed;
  fixed.adaptive = false;
  fixed.max_iterations = 200000;
  QpSolver plain(p, a, fixed), adaptive(p, a);
  const QpResult slow = plain.solve(q, lower, upper), quick = adaptive.solve(q, lower, upper);
  CHECK(slow.status == QpStatus::solved && quick.status == QpStatus::solved);
  CHECK_NEAR(largest_difference(slow.x, quick.x), 0, 1e-4);
  CHECK(quick.iterations <= slow.iterations);
}

// ---------------------------------------------------------------- models and regulators

TEST(sampling_a_double_integrator_is_exact) {
  const LinearSystem sampled = discretise(Matrix::of({{0, 1}, {0, 0}}), Matrix::of({{0}, {1}}), 0.1);
  const LinearSystem exact = double_integrator(0.1);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) CHECK_NEAR(sampled.a(i, j), exact.a(i, j), 1e-14);
    CHECK_NEAR(sampled.b(i, 0), exact.b(i, 0), 1e-14);
  }
}

TEST(regulator_satisfies_its_equation_and_settles) {
  const LinearSystem system = double_integrator(0.1);
  const Matrix q = Matrix::diagonal({1.0, 0.1}), r = Matrix::diagonal({0.1});
  const Lqr lqr = dlqr(system, q, r);
  const Matrix closed = system.a - system.b * lqr.gain;
  const Matrix again = q + lqr.gain.transpose() * r * lqr.gain + closed.transpose() * lqr.cost * closed;  // what the cost must equal
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) CHECK_NEAR(again(i, j), lqr.cost(i, j), 1e-7);
  }
  Vector x{1.0, 0.0};
  double cost = 0.0;
  for (int k = 0; k < 400; ++k) {
    const Vector u = (-1.0 * lqr.gain) * x;
    cost += dot(x, q * x) + 0.1 * u[0] * u[0];
    x = combine(system.a * x, 1.0, system.b * u);
  }
  CHECK_NEAR(largest(x), 0, 1e-6);
  CHECK_NEAR(cost, dot(Vector{1.0, 0.0}, lqr.cost * Vector{1.0, 0.0}), 1e-6);  // and that cost is what was promised
}

TEST(predictions_match_stepping_the_model) {
  const MpcProblem problem = double_integrator_problem(12, 1.0);
  Mpc controller(problem);
  std::mt19937_64 rng(11);
  const Vector x0 = random_vector(rng, 2), commands = random_vector(rng, 12);
  const Vector predicted = combine(controller.free_response() * x0, 1.0, controller.forced_response() * commands);
  Vector x = x0;
  for (std::size_t k = 0; k < 12; ++k) {
    x = combine(problem.system.a * x, 1.0, problem.system.b * Vector{commands[k]});
    CHECK_NEAR(predicted[2 * k], x[0], 1e-12);
    CHECK_NEAR(predicted[2 * k + 1], x[1], 1e-12);
  }
}

TEST(with_slack_limits_the_plan_is_the_regulator) {
  // limits too wide to matter and the regulator's own cost at the end: the first planned command is exactly -Kx
  const MpcProblem problem = double_integrator_problem(15, 1e3);
  const Lqr lqr = dlqr(problem.system, problem.q, problem.r);
  Mpc controller(problem);
  std::mt19937_64 rng(12);
  for (int trial = 0; trial < 20; ++trial) {
    const Vector x = random_vector(rng, 2);
    controller.reset();
    const Mpc::Step step = controller.control(x, {0.0, 0.0});
    CHECK(step.solved);
    CHECK_NEAR(step.u[0], ((-1.0 * lqr.gain) * x)[0], 1e-4);
  }
}

TEST(commands_never_leave_their_limits) {
  Mpc controller(double_integrator_problem(20, 0.5));
  const LinearSystem system = double_integrator(0.1);
  Vector x{5.0, 0.0};
  bool saturated = false;
  for (int k = 0; k < 300; ++k) {
    const Mpc::Step step = controller.control(x, {0.0, 0.0});
    CHECK(step.solved);
    for (double u : step.plan) CHECK(u >= -0.5 - 1e-6 && u <= 0.5 + 1e-6);
    saturated = saturated || std::abs(step.u[0]) > 0.499;
    x = combine(system.a * x, 1.0, system.b * step.u);
  }
  CHECK(saturated);
  CHECK_NEAR(largest(x), 0, 1e-3);
}

TEST(a_position_limit_is_kept_where_the_regulator_crosses_it) {
  // move from 0 to 1 with a wall at 1.02: the regulator, with its command clipped, overshoots through the wall
  const LinearSystem system = double_integrator(0.1);
  MpcProblem problem = double_integrator_problem(25, 1.0, 1.02);
  problem.q = Matrix::diagonal({1.0, 0.0});  // a tuning that cares about position only, and so arrives fast
  problem.r = Matrix::diagonal({0.01});
  const Lqr lqr = dlqr(system, problem.q, problem.r);
  problem.terminal = lqr.cost;
  Mpc controller(problem);
  Vector planned{0.0, 0.0}, regulated{0.0, 0.0};
  const Vector target{1.0, 0.0};
  double planned_peak = 0.0, regulated_peak = 0.0, slack = 0.0;
  for (int k = 0; k < 200; ++k) {
    const Mpc::Step step = controller.control(planned, target);
    slack = std::max(slack, step.slack);
    planned = combine(system.a * planned, 1.0, system.b * step.u);
    const double wanted = ((-1.0 * lqr.gain) * combine(regulated, -1.0, target))[0];
    regulated = combine(system.a * regulated, 1.0, system.b * Vector{std::min(std::max(wanted, -1.0), 1.0)});
    planned_peak = std::max(planned_peak, planned[0]);
    regulated_peak = std::max(regulated_peak, regulated[0]);
  }
  CHECK(regulated_peak > 1.03);
  CHECK(planned_peak <= 1.02 + 1e-4);
  CHECK_NEAR(slack, 0, 1e-4);
  CHECK_NEAR(planned[0], 1.0, 1e-3);
}

TEST(starting_outside_a_limit_still_gives_a_command) {
  // already past the wall: the limit cannot hold, the slack says by how much, and the plan heads back
  Mpc controller(double_integrator_problem(20, 1.0, 1.0));
  const Mpc::Step step = controller.control({1.5, 0.0}, {0.0, 0.0});
  CHECK(step.solved);
  CHECK(step.slack > 0.3);
  CHECK(step.u[0] < -0.9);
}

TEST(replanning_starts_from_the_last_plan) {
  Mpc controller(double_integrator_problem(30, 0.5));
  const LinearSystem system = double_integrator(0.1);
  Vector x{3.0, 0.0};
  const Mpc::Step first = controller.control(x, {0.0, 0.0});
  x = combine(system.a * x, 1.0, system.b * first.u);
  const Mpc::Step second = controller.control(x, {0.0, 0.0});
  controller.reset();
  const Mpc::Step cold = controller.control(x, {0.0, 0.0});
  CHECK(second.iterations < cold.iterations);
  CHECK_NEAR(second.u[0], cold.u[0], 1e-4);
  CHECK_THROWS(controller.control({1.0}, {0.0, 0.0}));
}

// ---------------------------------------------------------------- the cart and pole

TEST(free_motion_keeps_its_energy) {
  const CartPole plant;
  CartPole::State x{0.0, 0.3, 0.4, -0.2};
  const double before = plant.energy(x);
  for (int k = 0; k < 2000; ++k) x = plant.step(x, 0.0, 0.001);
  CHECK_NEAR(plant.energy(x), before, 1e-7);
}

TEST(upright_is_an_equilibrium_that_does_not_last) {
  const CartPole plant;
  const CartPole::State rest = plant.derivative({0.3, 0.0, 0.0, 0.0}, 0.0);
  for (double value : rest) CHECK_NEAR(value, 0, 1e-15);
  CartPole::State x{0.0, 0.0, 1e-3, 0.0};
  for (int k = 0; k < 300; ++k) x = plant.step(x, 0.0, 0.01);
  CHECK(std::abs(x[2]) > 0.5);  // left alone it falls
  CHECK(plant.derivative({0.0, 0.0, 0.0, 0.0}, 1.0)[1] > 0);  // a push to the right moves the cart right
  CHECK(plant.derivative({0.0, 0.0, 0.0, 0.0}, 1.0)[3] < 0);  // and tips the pole back
}

TEST(the_linear_model_matches_small_motions) {
  const CartPole plant;
  const LinearSystem model = plant.linearised(0.02);
  const CartPole::State x{0.01, -0.02, 0.005, 0.01};
  const CartPole::State next = plant.step(x, 0.3, 0.02);
  const Vector predicted = combine(model.a * Vector(x.begin(), x.end()), 1.0, model.b * Vector{0.3});
  for (std::size_t i = 0; i < 4; ++i) CHECK_NEAR(predicted[i], next[i], 2e-6);
}

TEST(the_controller_balances_the_pole_within_its_limits) {
  const CartPole plant;
  const double dt = 0.02;
  MpcProblem problem;
  problem.system = plant.linearised(dt);
  problem.q = Matrix::diagonal({1.0, 0.1, 10.0, 0.1});
  problem.r = Matrix::diagonal({0.01});
  problem.terminal = dlqr(problem.system, problem.q, problem.r).cost;
  problem.horizon = 40;
  problem.u_min = {-10.0};
  problem.u_max = {10.0};
  problem.x_min = {-0.5, -kInfinity, -kInfinity, -kInfinity};
  problem.x_max = {0.5, kInfinity, kInfinity, kInfinity};
  Mpc controller(problem);
  CartPole::State x{0.0, 0.0, 0.2, 0.0};  // 11 degrees off upright
  double furthest = 0.0;
  for (int k = 0; k < 400; ++k) {
    const Mpc::Step step = controller.control(Vector(x.begin(), x.end()), {0.0, 0.0, 0.0, 0.0});
    CHECK(std::abs(step.u[0]) <= 10.0 + 1e-9);
    x = plant.step(x, step.u[0], dt);
    furthest = std::max(furthest, std::abs(x[0]));
  }
  CHECK(furthest <= 0.5 + 1e-3);
  CHECK_NEAR(x[2], 0, 1e-3);
  CHECK_NEAR(x[0], 0, 1e-2);
}

int main() { return check::run_all(); }
