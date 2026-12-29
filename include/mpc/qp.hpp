// A solver for quadratic programs
//
//     minimise  1/2 x'Px + q'x   subject to   l <= Ax <= u
//
// by the alternating direction method of multipliers, in the form OSQP uses (Stellato et al., 2020). One linear
// system is factorised when the solver is built; every iteration after that is two triangular solves and a clamp.
// For model predictive control P and A stay the same from one time step to the next and only q, l and u move, so
// the factorisation is done once and each step starts from the last step's answer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mpc/matrix.hpp"

namespace mpc {

constexpr double kInfinity = 1e20;  // a bound at or beyond this is no bound

struct QpSettings {
  double rho = 0.1;            // weight on the constraint copies; adapted while solving unless adaptive is off
  double sigma = 1e-6;         // a little regularisation, so that P need only be positive semidefinite
  double relaxation = 1.6;     // over-relaxation, between 1 and 2
  double absolute = 1e-6;      // stop when both residuals are below absolute + relative * (the size of what they compare)
  double relative = 1e-6;
  int max_iterations = 4000;
  int check_every = 10;        // iterations between tests for stopping
  bool adaptive = true;        // rebalance rho when one residual is far larger than the other
  bool scale_rows = true;      // work with every constraint row scaled to unit size
  double infeasible = 1e-5;    // tolerance of the test for constraints that cannot all hold
};

enum class QpStatus { solved, max_iterations, infeasible };

struct QpResult {
  Vector x, z, y;              // the answer, Ax clamped into its bounds, and the multipliers of the constraints
  QpStatus status = QpStatus::max_iterations;
  int iterations = 0;
  int factorisations = 0;      // how often the system was factorised again while solving
  double primal_residual = 0.0, dual_residual = 0.0;
  double objective = 0.0;
};

class QpSolver {
 public:
  QpSolver(Matrix p, Matrix a, QpSettings settings = {}) : p_(std::move(p)), a_(std::move(a)), settings_(settings) {
    if (p_.rows() != p_.cols() || a_.cols() != p_.rows()) throw std::invalid_argument("QP: the sizes of P and A do not match");
    scale_.assign(a_.rows(), 1.0);
    if (settings_.scale_rows) {
      for (std::size_t i = 0; i < a_.rows(); ++i) {
        double size = 0.0;
        for (std::size_t j = 0; j < a_.cols(); ++j) size += a_(i, j) * a_(i, j);
        if (size > 0.0) scale_[i] = 1.0 / std::sqrt(size);
        for (std::size_t j = 0; j < a_.cols(); ++j) a_(i, j) *= scale_[i];
      }
    }
    equal_.assign(a_.rows(), false);
    rho_ = settings_.rho;
    factorise();
  }

  std::size_t unknowns() const { return p_.rows(); }
  std::size_t constraints() const { return a_.rows(); }
  double rho() const { return rho_; }

  // Solves for the given q, l and u. `warm` is an earlier result to start from (its x, z and y).
  QpResult solve(const Vector& q, const Vector& lower_bound, const Vector& upper_bound, const QpResult* warm = nullptr) {
    const std::size_t n = unknowns(), m = constraints();
    if (q.size() != n || lower_bound.size() != m || upper_bound.size() != m) throw std::invalid_argument("QP: the sizes of q, l and u do not match");
    std::vector<bool> equal(m);
    Vector lower(m), upper(m);  // the bounds of the scaled rows
    for (std::size_t i = 0; i < m; ++i) {
      if (lower_bound[i] > upper_bound[i]) throw std::invalid_argument("QP: a lower bound is above its upper bound");
      equal[i] = lower_bound[i] == upper_bound[i];
      lower[i] = lower_bound[i] <= -kInfinity ? -kInfinity : lower_bound[i] * scale_[i];
      upper[i] = upper_bound[i] >= kInfinity ? kInfinity : upper_bound[i] * scale_[i];
    }
    int factorisations = 0;
    if (equal != equal_) {  // equalities get a heavier weight, so which rows are equalities is part of the factorisation
      equal_ = equal;
      factorise();
      ++factorisations;
    }
    QpResult out;
    out.x = warm && warm->x.size() == n ? warm->x : Vector(n, 0.0);
    out.z.assign(m, 0.0);
    out.y.assign(m, 0.0);
    if (warm && warm->z.size() == m && warm->y.size() == m) {
      for (std::size_t i = 0; i < m; ++i) {
        out.z[i] = warm->z[i] * scale_[i];
        out.y[i] = warm->y[i] / scale_[i];
      }
    }
    Vector right(n), previous_y(m), weighted(m);
    const double alpha = settings_.relaxation;
    for (int iteration = 1; iteration <= settings_.max_iterations; ++iteration) {
      // x~ from (P + sigma I + A' R A) x~ = sigma x - q + A' (R z - y), R the diagonal of weights
      for (std::size_t i = 0; i < m; ++i) weighted[i] = weight(i) * out.z[i] - out.y[i];
      right = transpose_times(a_, weighted);
      for (std::size_t j = 0; j < n; ++j) right[j] += settings_.sigma * out.x[j] - q[j];
      factor_.solve_in_place(right);
      const Vector moved = a_ * right;
      previous_y = out.y;
      for (std::size_t j = 0; j < n; ++j) out.x[j] = alpha * right[j] + (1 - alpha) * out.x[j];
      for (std::size_t i = 0; i < m; ++i) {
        const double relaxed = alpha * moved[i] + (1 - alpha) * out.z[i];
        const double clamped = std::min(std::max(relaxed + out.y[i] / weight(i), lower[i]), upper[i]);
        out.y[i] += weight(i) * (relaxed - clamped);
        out.z[i] = clamped;
      }
      out.iterations = iteration;
      if (iteration % settings_.check_every != 0 && iteration != settings_.max_iterations) continue;

      // Residuals, in the units the problem was given in.
      const Vector ax = a_ * out.x, px = p_ * out.x, aty = transpose_times(a_, out.y);
      double gap = 0.0, primal_scale = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        gap = std::max(gap, std::abs(ax[i] - out.z[i]) / scale_[i]);
        primal_scale = std::max({primal_scale, std::abs(ax[i]) / scale_[i], std::abs(out.z[i]) / scale_[i]});
      }
      Vector slope(n);
      for (std::size_t j = 0; j < n; ++j) slope[j] = px[j] + q[j] + aty[j];
      out.primal_residual = gap;
      out.dual_residual = largest(slope);
      const double dual_scale = std::max({largest(px), largest(aty), largest(q)});
      if (out.primal_residual <= settings_.absolute + settings_.relative * primal_scale &&
          out.dual_residual <= settings_.absolute + settings_.relative * dual_scale) {
        out.status = QpStatus::solved;
        break;
      }
      if (cannot_hold(combine(out.y, -1.0, previous_y), lower, upper)) {
        out.status = QpStatus::infeasible;
        break;
      }
      if (settings_.adaptive && iteration % (5 * settings_.check_every) == 0) {
        const double primal = out.primal_residual / std::max(primal_scale, 1e-12), dual = out.dual_residual / std::max(dual_scale, 1e-12);
        const double wanted = std::min(std::max(rho_ * std::sqrt(primal / std::max(dual, 1e-12)), 1e-6), 1e6);
        if (wanted > 5 * rho_ || wanted < 0.2 * rho_) {
          rho_ = wanted;
          factorise();
          ++factorisations;
        }
      }
    }
    for (std::size_t i = 0; i < m; ++i) {
      out.z[i] /= scale_[i];
      out.y[i] *= scale_[i];
    }
    out.factorisations = factorisations;
    out.objective = 0.5 * dot(out.x, p_ * out.x) + dot(q, out.x);
    return out;
  }

 private:
  double weight(std::size_t row) const { return equal_[row] ? 1e3 * rho_ : rho_; }

  void factorise() {
    const std::size_t n = unknowns(), m = constraints();
    Matrix system = p_;
    for (std::size_t j = 0; j < n; ++j) system(j, j) += settings_.sigma;
    for (std::size_t i = 0; i < m; ++i) {
      const double w = weight(i);
      for (std::size_t j = 0; j < n; ++j) {
        const double scaled = w * a_(i, j);
        if (scaled == 0.0) continue;
        for (std::size_t k = 0; k < n; ++k) system(j, k) += scaled * a_(i, k);
      }
    }
    factor_ = Cholesky(system);
  }

  // If the multipliers keep growing in a direction dy with A'dy = 0 and u'max(dy, 0) + l'min(dy, 0) < 0, no x
  // satisfies all the constraints (the certificate of Banjac et al., 2019).
  bool cannot_hold(const Vector& dy, const Vector& lower, const Vector& upper) const {
    const double size = largest(dy);
    if (size < 1e-12) return false;
    if (largest(transpose_times(a_, dy)) > settings_.infeasible * size) return false;
    double support = 0.0;
    for (std::size_t i = 0; i < dy.size(); ++i) {
      if (dy[i] > 0) {
        if (upper[i] >= kInfinity) return false;
        support += upper[i] * dy[i];
      } else if (dy[i] < 0) {
        if (lower[i] <= -kInfinity) return false;
        support += lower[i] * dy[i];
      }
    }
    return support < -settings_.infeasible * size;
  }

  Matrix p_, a_;  // a_ holds the rows after scaling
  QpSettings settings_;
  Vector scale_;
  std::vector<bool> equal_;
  double rho_ = 0.1;
  Cholesky factor_;
};

}  // namespace mpc
