// The closed-loop experiments behind the README: writes <folder>/study.json and <folder>/traces.csv.
//
//   build/study results
//
// A pole on a cart is balanced by a regulator whose force is simply clipped and by model predictive control that
// knows the force limit and the ends of the track; a mass is driven to a point next to a wall; and the solver is
// run with its parts switched off one at a time.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mpc/matrix.hpp"
#include "mpc/mpc.hpp"
#include "mpc/qp.hpp"
#include "mpc/systems.hpp"

using namespace mpc;

namespace {

constexpr double kDt = 0.02, kForce = 10.0, kTrack = 0.6, kPi = 3.14159265358979323846;

struct Run {
  std::vector<double> time, position, angle, force;
  bool upright = true;      // never fell past horizontal and ended balanced
  double furthest = 0.0;    // largest distance of the cart from the middle of the track
  int worst_iterations = 0;
  std::vector<int> iterations;
};

using Controller = std::function<double(const CartPole::State&, int&)>;

Run simulate(const CartPole& plant, const Controller& controller, CartPole::State x, double seconds) {
  Run out;
  const int steps = static_cast<int>(std::round(seconds / kDt));
  for (int k = 0; k < steps; ++k) {
    int iterations = 0;
    const double force = std::min(std::max(controller(x, iterations), -kForce), kForce);
    out.time.push_back(k * kDt);
    out.position.push_back(x[0]);
    out.angle.push_back(x[2]);
    out.force.push_back(force);
    out.iterations.push_back(iterations);
    out.worst_iterations = std::max(out.worst_iterations, iterations);
    x = plant.step(x, force, kDt);
    out.furthest = std::max(out.furthest, std::abs(x[0]));
    if (std::abs(x[2]) > kPi / 2) {
      out.upright = false;
      break;
    }
  }
  out.upright = out.upright && std::abs(x[2]) < 0.02 && std::abs(x[3]) < 0.05;
  return out;
}

// Tolerances for control: a force is wanted to about a thousandth of a newton, not to six digits.
QpSettings control_settings() {
  QpSettings settings;
  settings.absolute = settings.relative = 1e-4;
  return settings;
}

MpcProblem cart_pole_problem(const CartPole& plant, std::size_t horizon, bool track, double position_weight = 10.0) {
  MpcProblem problem;
  problem.system = plant.linearised(kDt);
  problem.slack_weight = 1e8;  // the ends of the track are as good as hard
  problem.q = Matrix::diagonal({position_weight, 0.1, 10.0, 0.1});
  problem.r = Matrix::diagonal({0.01});
  problem.terminal = dlqr(problem.system, problem.q, problem.r).cost;
  problem.horizon = horizon;
  problem.u_min = {-kForce};
  problem.u_max = {kForce};
  if (track) {
    problem.x_min = {-kTrack, -kInfinity, -kInfinity, -kInfinity};
    problem.x_max = {kTrack, kInfinity, kInfinity, kInfinity};
  }
  return problem;
}

Controller regulator(const CartPole& plant, double target = 0.0, double position_weight = 10.0) {
  const MpcProblem problem = cart_pole_problem(plant, 1, false, position_weight);
  const Matrix gain = dlqr(problem.system, problem.q, problem.r).gain;
  return [gain, target](const CartPole::State& x, int&) {
    double force = -gain(0, 0) * (x[0] - target);
    for (std::size_t i = 1; i < 4; ++i) force -= gain(0, i) * x[i];
    return force;
  };
}

// Seconds until the cart is within 2 cm of the target and nearly still, or -1 if it never is.
double arrival(const Run& run, double target) {
  for (std::size_t k = 1; k < run.position.size(); ++k) {
    if (std::abs(run.position[k] - target) < 0.02 && std::abs(run.position[k] - run.position[k - 1]) < 0.02 * kDt) return run.time[k];
  }
  return -1.0;
}

Controller predictive(std::shared_ptr<Mpc> controller, double target = 0.0) {
  return [controller, target](const CartPole::State& x, int& iterations) {
    const Mpc::Step step = controller->control(Vector(x.begin(), x.end()), {target, 0.0, 0.0, 0.0});
    iterations = step.iterations;
    return step.u[0];
  };
}

// The largest lean (degrees, in quarter-degree steps) from which the pole is brought upright, with and without
// also asking that the cart stays on the track.
std::array<double, 2> largest_lean(const CartPole& plant, const std::function<Controller()>& make) {
  std::array<double, 2> out{0.0, 0.0};
  std::array<bool, 2> going{true, true};
  for (double degrees = 0.25; degrees <= 60.0 && (going[0] || going[1]); degrees += 0.25) {
    const Run run = simulate(plant, make(), {0.0, 0.0, degrees * kPi / 180, 0.0}, 6.0);
    const std::array<bool, 2> passed{run.upright, run.upright && run.furthest <= kTrack + 1e-3};
    for (std::size_t i = 0; i < 2; ++i) {
      if (going[i] && passed[i]) out[i] = degrees;
      if (!passed[i]) going[i] = false;
    }
  }
  return out;
}

double median(std::vector<int> values) {
  std::sort(values.begin(), values.end());
  return values.empty() ? 0.0 : values[values.size() / 2];
}

std::string number(double value, int digits = 4) {
  std::ostringstream out;
  out << std::setprecision(digits) << std::fixed << value;
  return out.str();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string folder = argc > 1 ? argv[1] : "results";
  const CartPole plant;
  std::ostringstream json;
  json << "{\n \"cart_pole\": {\"dt\": " << kDt << ", \"force_limit\": " << kForce << ", \"track\": " << kTrack << ",\n  \"largest_lean\": {\n";

  // 1. How far the pole may lean and still be saved.
  std::cout << "| Controller | Largest lean saved | ... with the cart kept on the track |\n|---|---|---|\n";
  const std::array<double, 2> plain = largest_lean(plant, [&] { return regulator(plant); });
  std::cout << "| Regulator, force clipped | " << number(plain[0], 2) << " deg | " << number(plain[1], 2) << " deg |\n";
  json << "   \"Regulator, force clipped\": {\"upright\": " << plain[0] << ", \"on_track\": " << plain[1] << "}";
  for (std::size_t horizon : {10u, 20u, 40u}) {
    for (bool track : {false, true}) {
      const auto make = [&] { return predictive(std::make_shared<Mpc>(cart_pole_problem(plant, horizon, track), control_settings())); };
      const std::array<double, 2> found = largest_lean(plant, make);
      const std::string name = std::string("Predictive, ") + std::to_string(horizon) + " steps ahead" + (track ? ", knows the track" : "");
      std::cout << "| " << name << " | " << number(found[0], 2) << " deg | " << number(found[1], 2) << " deg |\n";
      json << ",\n   \"" << name << "\": {\"upright\": " << found[0] << ", \"on_track\": " << found[1] << "}";
    }
  }
  // Twice as far ahead, the predictions of this unstable plant grow large and the problem needs solving more exactly.
  for (double tolerance : {1e-4, 1e-6}) {
    QpSettings settings;
    settings.absolute = settings.relative = tolerance;
    const auto make = [&] { return predictive(std::make_shared<Mpc>(cart_pole_problem(plant, 80, true), settings)); };
    const std::array<double, 2> found = largest_lean(plant, make);
    const std::string name = std::string("Predictive, 80 steps ahead, knows the track, tolerance ") + (tolerance > 1e-5 ? "1e-4" : "1e-6");
    std::cout << "| " << name << " | " << number(found[0], 2) << " deg | " << number(found[1], 2) << " deg |\n";
    json << ",\n   \"" << name << "\": {\"upright\": " << found[0] << ", \"on_track\": " << found[1] << "}";
  }
  json << "\n  },\n";

  // How large the predictions get: the largest entry of the matrix that takes planned commands to future states.
  json << "  \"largest_prediction_entry\": {";
  for (std::size_t horizon : {40u, 80u}) {
    const Mpc controller(cart_pole_problem(plant, horizon, true), control_settings());
    const Matrix& forced = controller.forced_response();
    double biggest = 0.0;
    for (std::size_t i = 0; i < forced.rows(); ++i) {
      for (std::size_t j = 0; j < forced.cols(); ++j) biggest = std::max(biggest, std::abs(forced(i, j)));
    }
    std::cout << "Largest entry of the prediction matrix, " << horizon << " steps ahead: " << number(biggest, 2) << "\n";
    json << (horizon == 40 ? "" : ", ") << "\"" << horizon << "\": " << number(biggest, 3);
  }
  json << "},\n";

  // 2. A move that starts 2 cm from the left end of the track. To go right the cart must first back up, to tip
  //    the pole the way it is about to go; the question is how far.
  const CartPole::State at_the_end{-kTrack + 0.02, 0.0, 0.0, 0.0};
  const double target = 0.4;
  std::cout << "\n| Tuning | Controller | Furthest left | Off the track by | Arrives after | Pole kept up |\n|---|---|---|---|---|---|\n";
  json << "  \"move\": {\"start\": " << at_the_end[0] << ", \"target\": " << target << ", \"rows\": [\n";
  Run shown_regulator, shown_predictive;
  bool first_row = true;
  for (double weight : {10.0, 100.0}) {
    const Run plain_run = simulate(plant, regulator(plant, target, weight), at_the_end, 6.0);
    const Run planned_run = simulate(plant, predictive(std::make_shared<Mpc>(cart_pole_problem(plant, 40, true, weight), control_settings()), target), at_the_end, 6.0);
    if (weight == 10.0) {
      shown_regulator = plain_run;
      shown_predictive = planned_run;
    }
    for (const auto& [name, run] : {std::pair<std::string, const Run&>{"Regulator, force clipped", plain_run}, {"Predictive, knows the track", planned_run}}) {
      const double leftmost = *std::min_element(run.position.begin(), run.position.end());
      const double off = std::max(0.0, -kTrack - leftmost);
      std::cout << "| position weight " << weight << " | " << name << " | " << number(leftmost, 3) << " m | " << number(100 * off, 1) << " cm | "
                << (run.upright ? number(arrival(run, target), 2) + " s" : std::string("never")) << " | " << (run.upright ? "yes" : "no") << " |\n";
      json << (first_row ? "" : ",\n") << "   {\"position_weight\": " << weight << ", \"controller\": \"" << name << "\", \"leftmost\": " << number(leftmost)
           << ", \"off_track_cm\": " << number(100 * off, 2) << ", \"arrives\": " << (run.upright ? number(arrival(run, target), 2) : "null")
           << ", \"upright\": " << (run.upright ? "true" : "false") << "}";
      first_row = false;
    }
  }
  json << "\n  ]}\n },\n";

  // 4. A mass sent to a point 2 cm from a wall, with a tuning that only cares about position.
  {
    const LinearSystem system = double_integrator(0.1);
    MpcProblem problem;
    problem.system = system;
    problem.q = Matrix::diagonal({1.0, 0.0});
    problem.r = Matrix::diagonal({0.01});
    const Lqr lqr = dlqr(system, problem.q, problem.r);
    problem.terminal = lqr.cost;
    problem.horizon = 25;
    problem.u_min = {-1.0};
    problem.u_max = {1.0};
    problem.x_min = {-kInfinity, -kInfinity};
    problem.x_max = {1.02, kInfinity};
    Mpc controller(problem, control_settings());
    Vector planned_state{0.0, 0.0}, regulated{0.0, 0.0};
    double planned_peak = 0.0, regulated_peak = 0.0;
    int planned_arrival = -1, regulated_arrival = -1;
    for (int k = 0; k < 200; ++k) {
      const Mpc::Step step = controller.control(planned_state, {1.0, 0.0});
      planned_state = combine(system.a * planned_state, 1.0, system.b * step.u);
      const double wanted = -(lqr.gain(0, 0) * (regulated[0] - 1.0) + lqr.gain(0, 1) * regulated[1]);
      regulated = combine(system.a * regulated, 1.0, system.b * Vector{std::min(std::max(wanted, -1.0), 1.0)});
      planned_peak = std::max(planned_peak, planned_state[0]);
      regulated_peak = std::max(regulated_peak, regulated[0]);
      if (planned_arrival < 0 && std::abs(planned_state[0] - 1.0) < 0.02 && std::abs(planned_state[1]) < 0.02) planned_arrival = k + 1;
      if (regulated_arrival < 0 && std::abs(regulated[0] - 1.0) < 0.02 && std::abs(regulated[1]) < 0.02) regulated_arrival = k + 1;
    }
    std::cout << "A mass sent 1 m to a point 2 cm from a wall: the regulator peaks at " << number(regulated_peak, 3) << " m and settles after "
              << number(0.1 * regulated_arrival, 1) << " s; the predictive controller peaks at " << number(planned_peak, 3) << " m and settles after "
              << number(0.1 * planned_arrival, 1) << " s.\n";
    json << " \"wall\": {\"wall\": 1.02, \"regulator_peak\": " << number(regulated_peak) << ", \"predictive_peak\": " << number(planned_peak)
         << ", \"regulator_settles\": " << number(0.1 * regulated_arrival, 1) << ", \"predictive_settles\": " << number(0.1 * planned_arrival, 1) << "},\n";
  }

  // 5. The solver with its parts switched off, on the move above (40 steps ahead, track known, position weight 10).
  std::cout << "\n| Solver | Iterations a step: median | 99 in 100 within | Worst | Steps solved |\n|---|---|---|---|---|\n";
  json << " \"solver\": {\n";
  struct Variant {
    std::string name;
    bool scale, adaptive, warm;
    double tolerance;
  };
  const std::vector<Variant> variants{{"As built", true, true, true, 1e-4}, {"No row scaling", false, true, true, 1e-4}, {"Fixed weight", true, false, true, 1e-4},
                                      {"Cold start every step", true, true, false, 1e-4}, {"Tolerance of a millionth", true, true, true, 1e-6}};
  for (std::size_t v = 0; v < variants.size(); ++v) {
    QpSettings settings;
    settings.scale_rows = variants[v].scale;
    settings.adaptive = variants[v].adaptive;
    settings.absolute = settings.relative = variants[v].tolerance;
    const auto controller = std::make_shared<Mpc>(cart_pole_problem(plant, 40, true), settings);
    const bool warm = variants[v].warm;
    int solved = 0, steps = 0;
    const Controller wrapped = [&](const CartPole::State& x, int& iterations) {
      if (!warm) controller->reset();
      const Mpc::Step step = controller->control(Vector(x.begin(), x.end()), {target, 0.0, 0.0, 0.0});
      iterations = step.iterations;
      solved += step.solved;
      ++steps;
      return step.u[0];
    };
    const Run run = simulate(plant, wrapped, at_the_end, 6.0);
    std::vector<int> sorted = run.iterations;
    std::sort(sorted.begin(), sorted.end());
    const int most = sorted[sorted.size() * 99 / 100];
    const double leftmost = *std::min_element(run.position.begin(), run.position.end());
    std::cout << "| " << variants[v].name << " | " << median(run.iterations) << " | " << most << " | " << run.worst_iterations << " | " << solved << " of "
              << steps << " |\n";
    json << "  \"" << variants[v].name << "\": {\"median_iterations\": " << median(run.iterations) << ", \"p99_iterations\": " << most
         << ", \"worst_iterations\": " << run.worst_iterations << ", \"solved\": " << solved << ", \"steps\": " << steps << ", \"leftmost\": "
         << number(leftmost) << "}" << (v + 1 < variants.size() ? ",\n" : "\n");
  }
  json << " }\n}\n";

  std::ofstream summary(folder + "/study.json");
  std::ofstream traces(folder + "/traces.csv");
  if (!summary || !traces) {
    std::cerr << "cannot write to " << folder << ": does the folder exist?\n";
    return 1;
  }
  summary << json.str();
  traces << "time,regulator_position,regulator_angle,regulator_force,predictive_position,predictive_angle,predictive_force\n";
  for (std::size_t k = 0; k < std::min(shown_regulator.time.size(), shown_predictive.time.size()); ++k) {
    traces << number(shown_regulator.time[k], 2) << "," << number(shown_regulator.position[k]) << "," << number(shown_regulator.angle[k]) << ","
           << number(shown_regulator.force[k], 3) << "," << number(shown_predictive.position[k]) << "," << number(shown_predictive.angle[k]) << ","
           << number(shown_predictive.force[k], 3) << "\n";
  }
  return 0;
}
