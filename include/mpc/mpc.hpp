// Linear model predictive control, and the linear-quadratic regulator it is compared with.
//
// At every time step the controller plans the next `horizon` commands for the model x+ = Ax + Bu so as to keep the
// state near a reference with little effort, subject to limits on the commands and on the states, carries out the
// first command, and plans again. The states are eliminated, so the unknowns are the commands alone; the limits on
// states are soft (one shared slack, heavily penalised), so the problem always has an answer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mpc/matrix.hpp"
#include "mpc/qp.hpp"

namespace mpc {

struct LinearSystem {
  Matrix a, b;  // x+ = a x + b u
};

// The discrete system that a continuous one (dx/dt = a x + b u) becomes when u is held for dt at a time.
inline LinearSystem discretise(const Matrix& a, const Matrix& b, double dt) {
  const std::size_t n = a.rows(), m = b.cols();
  Matrix joint(n + m, n + m);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) joint(i, j) = a(i, j) * dt;
    for (std::size_t j = 0; j < m; ++j) joint(i, n + j) = b(i, j) * dt;
  }
  const Matrix grown = expm(joint);
  LinearSystem out{Matrix(n, n), Matrix(n, m)};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) out.a(i, j) = grown(i, j);
    for (std::size_t j = 0; j < m; ++j) out.b(i, j) = grown(i, n + j);
  }
  return out;
}

struct Lqr {
  Matrix gain;  // u = -gain x
  Matrix cost;  // x' cost x is the cost of everything still to come from state x
};

// The infinite-horizon regulator, by iterating the Riccati recursion until it stops changing.
inline Lqr dlqr(const LinearSystem& system, const Matrix& q, const Matrix& r, double tolerance = 1e-10, int max_iterations = 100000) {
  const Matrix at = system.a.transpose(), bt = system.b.transpose();
  const std::size_t n = system.a.rows(), m = system.b.cols();
  Matrix cost = q, gain(m, n);
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    const Matrix btp = bt * cost;
    const Cholesky factor(r + btp * system.b);
    const Matrix right = btp * system.a;
    for (std::size_t j = 0; j < n; ++j) {
      Vector column(m);
      for (std::size_t i = 0; i < m; ++i) column[i] = right(i, j);
      factor.solve_in_place(column);
      for (std::size_t i = 0; i < m; ++i) gain(i, j) = column[i];
    }
    const Matrix next = q + at * cost * (system.a - system.b * gain);
    double change = 0.0, size = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        change = std::max(change, std::abs(next(i, j) - cost(i, j)));
        size = std::max(size, std::abs(next(i, j)));
      }
    }
    cost = next;
    if (change <= tolerance * std::max(1.0, size)) return {gain, cost};
  }
  throw std::runtime_error("dlqr: the Riccati recursion did not settle");
}

struct MpcProblem {
  LinearSystem system;
  Matrix q, r;             // weights on the state error and on the command at every step
  Matrix terminal;         // weight on the state error at the end of the horizon (the regulator's cost is the usual choice)
  std::size_t horizon = 20;
  Vector u_min, u_max;     // limits on each command
  Vector x_min, x_max;     // limits on each state; +-kInfinity for none
  double slack_weight = 1e6;
};

class Mpc {
 public:
  struct Step {
    Vector u;              // the command to carry out now
    Vector plan;           // all the planned commands, in order
    double slack = 0.0;    // how far the plan leaves the state limits (0 when it keeps them)
    int iterations = 0;
    bool solved = false;
  };

  explicit Mpc(MpcProblem problem, QpSettings settings = {}) : problem_(std::move(problem)) {
    const std::size_t n = states(), m = commands(), horizon = problem_.horizon;
    if (problem_.u_min.size() != m || problem_.u_max.size() != m) throw std::invalid_argument("MPC: one command limit per command is needed");
    if (problem_.x_min.empty()) problem_.x_min.assign(n, -kInfinity);
    if (problem_.x_max.empty()) problem_.x_max.assign(n, kInfinity);
    if (problem_.x_min.size() != n || problem_.x_max.size() != n) throw std::invalid_argument("MPC: one state limit per state is needed");
    // Predictions: the stacked states x1 .. xN are free * x0 + forced * (u0 .. uN-1).
    free_ = Matrix(horizon * n, n);
    forced_ = Matrix(horizon * n, horizon * m);
    Matrix power = Matrix::identity(n);
    std::vector<Matrix> responses;  // a^k b
    for (std::size_t k = 0; k < horizon; ++k) {
      responses.push_back(power * problem_.system.b);
      power = power * problem_.system.a;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) free_(k * n + i, j) = power(i, j);
      }
    }
    for (std::size_t k = 0; k < horizon; ++k) {
      for (std::size_t step = 0; step <= k; ++step) {
        const Matrix& response = responses[k - step];
        for (std::size_t i = 0; i < n; ++i) {
          for (std::size_t j = 0; j < m; ++j) forced_(k * n + i, step * m + j) = response(i, j);
        }
      }
    }
    // Cost: 1/2 sum (x - reference)' q (x - reference) + 1/2 sum u' r u, with `terminal` in place of q at the end.
    weighted_ = Matrix(horizon * n, horizon * m);  // (stacked weights) * forced
    for (std::size_t k = 0; k < horizon; ++k) {
      const Matrix& weight = k + 1 == horizon ? problem_.terminal : problem_.q;
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t col = 0; col < horizon * m; ++col) {
          double sum = 0.0;
          for (std::size_t j = 0; j < n; ++j) sum += weight(i, j) * forced_(k * n + j, col);
          weighted_(k * n + i, col) = sum;
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (problem_.x_max[i] < kInfinity) limited_.push_back({i, true});
      if (problem_.x_min[i] > -kInfinity) limited_.push_back({i, false});
    }
    const bool soft = !limited_.empty();
    const std::size_t unknowns = horizon * m + (soft ? 1 : 0);
    Matrix p(unknowns, unknowns);
    const Matrix hessian = forced_.transpose() * weighted_;
    for (std::size_t i = 0; i < horizon * m; ++i) {
      for (std::size_t j = 0; j < horizon * m; ++j) p(i, j) = 0.5 * (hessian(i, j) + hessian(j, i));
    }
    for (std::size_t k = 0; k < horizon; ++k) {
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) p(k * m + i, k * m + j) += problem_.r(i, j);
      }
    }
    if (soft) {
      // The slack is counted in units that give it the same curvature as a typical command, which keeps the
      // problem well scaled however heavy its penalty is.
      double typical = 0.0;
      for (std::size_t i = 0; i < horizon * m; ++i) typical += p(i, i) / static_cast<double>(horizon * m);
      slack_scale_ = std::sqrt(problem_.slack_weight / typical);
      p(unknowns - 1, unknowns - 1) = typical;
    }
    // Constraints: each command within its limits; each limited state within its limit give or take the slack; slack >= 0.
    const std::size_t rows = horizon * m + horizon * limited_.size() + (soft ? 1 : 0);
    Matrix a(rows, unknowns);
    for (std::size_t i = 0; i < horizon * m; ++i) a(i, i) = 1.0;
    for (std::size_t k = 0; k < horizon; ++k) {
      for (std::size_t c = 0; c < limited_.size(); ++c) {
        const std::size_t row = horizon * m + k * limited_.size() + c;
        for (std::size_t col = 0; col < horizon * m; ++col) a(row, col) = forced_(k * n + limited_[c].state, col);
        a(row, unknowns - 1) = (limited_[c].upper ? -1.0 : 1.0) / slack_scale_;
      }
    }
    if (soft) a(rows - 1, unknowns - 1) = 1.0;
    solver_ = std::make_unique<QpSolver>(std::move(p), std::move(a), settings);
  }

  std::size_t states() const { return problem_.system.a.rows(); }
  std::size_t commands() const { return problem_.system.b.cols(); }
  const Matrix& free_response() const { return free_; }
  const Matrix& forced_response() const { return forced_; }

  void reset() { have_last_ = false; }

  // The command for state x, steering towards the state `reference`.
  Step control(const Vector& x, const Vector& reference) {
    const std::size_t n = states(), m = commands(), horizon = problem_.horizon;
    if (x.size() != n || reference.size() != n) throw std::invalid_argument("MPC: the state and the reference must have one entry per state");
    const bool soft = !limited_.empty();
    const Vector drift = free_ * x;  // where the states go with no commands at all
    Vector error(horizon * n);
    for (std::size_t k = 0; k < horizon; ++k) {
      for (std::size_t i = 0; i < n; ++i) error[k * n + i] = drift[k * n + i] - reference[i];
    }
    Vector q = transpose_times(weighted_, error);
    if (soft) q.push_back(problem_.slack_weight * 1e-3 / slack_scale_);  // a small linear price too, so the slack is exactly 0 when it can be
    const std::size_t rows = solver_->constraints();
    Vector lower(rows), upper(rows);
    for (std::size_t k = 0; k < horizon; ++k) {
      for (std::size_t i = 0; i < m; ++i) {
        lower[k * m + i] = problem_.u_min[i];
        upper[k * m + i] = problem_.u_max[i];
      }
      for (std::size_t c = 0; c < limited_.size(); ++c) {
        const std::size_t row = horizon * m + k * limited_.size() + c, state = limited_[c].state;
        if (limited_[c].upper) {
          lower[row] = -kInfinity;
          upper[row] = problem_.x_max[state] - drift[k * n + state];
        } else {
          lower[row] = problem_.x_min[state] - drift[k * n + state];
          upper[row] = kInfinity;
        }
      }
    }
    if (soft) {
      lower[rows - 1] = 0.0;
      upper[rows - 1] = kInfinity;
    }
    if (have_last_) {  // start from the last plan moved one step on
      for (std::size_t i = 0; i + m < horizon * m; ++i) last_.x[i] = last_.x[i + m];
    }
    last_ = solver_->solve(q, lower, upper, have_last_ ? &last_ : nullptr);
    have_last_ = true;
    Step out;
    out.plan.assign(last_.x.begin(), last_.x.begin() + static_cast<std::ptrdiff_t>(horizon * m));
    out.u.assign(out.plan.begin(), out.plan.begin() + static_cast<std::ptrdiff_t>(m));
    for (std::size_t i = 0; i < m; ++i) out.u[i] = std::min(std::max(out.u[i], problem_.u_min[i]), problem_.u_max[i]);
    out.slack = soft ? std::max(0.0, last_.x.back()) / slack_scale_ : 0.0;
    out.iterations = last_.iterations;
    out.solved = last_.status == QpStatus::solved;
    return out;
  }

 private:
  struct Limited {
    std::size_t state;
    bool upper;
  };

  MpcProblem problem_;
  Matrix free_, forced_, weighted_;
  std::vector<Limited> limited_;
  double slack_scale_ = 1.0;
  std::unique_ptr<QpSolver> solver_;
  QpResult last_;
  bool have_last_ = false;
};

}  // namespace mpc
