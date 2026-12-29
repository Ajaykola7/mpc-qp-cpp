// The two plants the controllers are tried on: a mass pushed along a line, and a pole balanced on a cart.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "mpc/matrix.hpp"
#include "mpc/mpc.hpp"

namespace mpc {

// A unit mass on a line: state (position, velocity), command acceleration. Its sampled model is exact.
inline LinearSystem double_integrator(double dt) {
  return {Matrix::of({{1.0, dt}, {0.0, 1.0}}), Matrix::of({{0.5 * dt * dt}, {dt}})};
}

// A pole hinged on a cart that is pushed along a track. State (cart position, cart velocity, pole angle from
// upright, pole angular velocity); command the horizontal force on the cart. No friction.
struct CartPole {
  double cart_mass = 1.0, pole_mass = 0.1, half_length = 0.5, gravity = 9.81;

  using State = std::array<double, 4>;

  State derivative(const State& x, double force) const {
    const double total = cart_mass + pole_mass, sine = std::sin(x[2]), cosine = std::cos(x[2]);
    const double shared = (force + pole_mass * half_length * x[3] * x[3] * sine) / total;
    const double angular = (gravity * sine - cosine * shared) / (half_length * (4.0 / 3.0 - pole_mass * cosine * cosine / total));
    return {x[1], shared - pole_mass * half_length * angular * cosine / total, x[3], angular};
  }

  // One step of the fourth-order Runge-Kutta method with the force held.
  State step(const State& x, double force, double dt) const {
    const auto moved = [](const State& from, const State& slope, double by) {
      State out{};
      for (std::size_t i = 0; i < 4; ++i) out[i] = from[i] + by * slope[i];
      return out;
    };
    const State k1 = derivative(x, force), k2 = derivative(moved(x, k1, 0.5 * dt), force);
    const State k3 = derivative(moved(x, k2, 0.5 * dt), force), k4 = derivative(moved(x, k3, dt), force);
    State out{};
    for (std::size_t i = 0; i < 4; ++i) out[i] = x[i] + dt / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    return out;
  }

  // Kinetic plus potential energy, which the free motion keeps.
  double energy(const State& x) const {
    const double sine = std::sin(x[2]), cosine = std::cos(x[2]);
    const double vx = x[1] + half_length * x[3] * cosine, vy = -half_length * x[3] * sine;
    const double spin = pole_mass * half_length * half_length / 3.0;  // a uniform rod about its middle
    return 0.5 * cart_mass * x[1] * x[1] + 0.5 * pole_mass * (vx * vx + vy * vy) + 0.5 * spin * x[3] * x[3] +
           pole_mass * gravity * half_length * cosine;
  }

  // The model near upright and at rest, sampled every dt: slopes taken by small differences of `derivative`.
  LinearSystem linearised(double dt) const {
    const double h = 1e-6;
    Matrix a(4, 4), b(4, 1);
    for (std::size_t j = 0; j < 4; ++j) {
      State up{}, down{};
      up[j] = h;
      down[j] = -h;
      const State high = derivative(up, 0.0), low = derivative(down, 0.0);
      for (std::size_t i = 0; i < 4; ++i) a(i, j) = (high[i] - low[i]) / (2 * h);
    }
    const State high = derivative(State{}, h), low = derivative(State{}, -h);
    for (std::size_t i = 0; i < 4; ++i) b(i, 0) = (high[i] - low[i]) / (2 * h);
    return discretise(a, b, dt);
  }
};

}  // namespace mpc
