// How long one control step takes: writes <folder>/bench.json.
//
//   build/bench results
//
// The cart and pole make the move from the end of the track (see apps/study.cpp) under model predictive control
// with 10 to 80 steps of lookahead. Every control step is timed: building the problem's vectors, solving, reading
// the command. Timings depend on the machine; the iteration counts do not.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mpc/matrix.hpp"
#include "mpc/mpc.hpp"
#include "mpc/qp.hpp"
#include "mpc/systems.hpp"

using namespace mpc;

namespace {

struct Timing {
  double median_us, p99_us, worst_us, build_ms;
  int median_iterations, worst_iterations;
  std::size_t unknowns, constraints;
};

Timing measure(std::size_t horizon, bool warm) {
  const CartPole plant;
  const double dt = 0.02, track = 0.6;
  MpcProblem problem;
  problem.system = plant.linearised(dt);
  problem.slack_weight = 1e8;
  problem.q = Matrix::diagonal({10.0, 0.1, 10.0, 0.1});
  problem.r = Matrix::diagonal({0.01});
  problem.terminal = dlqr(problem.system, problem.q, problem.r).cost;
  problem.horizon = horizon;
  problem.u_min = {-10.0};
  problem.u_max = {10.0};
  problem.x_min = {-track, -kInfinity, -kInfinity, -kInfinity};
  problem.x_max = {track, kInfinity, kInfinity, kInfinity};
  QpSettings settings;
  settings.absolute = settings.relative = horizon > 40 ? 1e-6 : 1e-4;
  const auto begin = std::chrono::steady_clock::now();
  Mpc controller(problem, settings);
  const double build = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
  std::vector<double> times;
  std::vector<int> iterations;
  for (int repeat = 0; repeat < 5; ++repeat) {
    controller.reset();
    CartPole::State x{-track + 0.02, 0.0, 0.0, 0.0};
    for (int k = 0; k < 300; ++k) {
      if (!warm) controller.reset();
      const auto start = std::chrono::steady_clock::now();
      const Mpc::Step step = controller.control(Vector(x.begin(), x.end()), {0.4, 0.0, 0.0, 0.0});
      times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
      iterations.push_back(step.iterations);
      x = plant.step(x, step.u[0], dt);
    }
  }
  std::sort(times.begin(), times.end());
  std::sort(iterations.begin(), iterations.end());
  return {times[times.size() / 2], times[times.size() * 99 / 100], times.back(), build, iterations[iterations.size() / 2], iterations.back(),
          horizon + 1, horizon + 2 * horizon + 1};
}

}  // namespace

int main(int argc, char** argv) {
  const std::string folder = argc > 1 ? argv[1] : "results";
  std::ostringstream json;
  json << "{\n \"control_period_us\": 20000,\n \"rows\": [\n";
  std::cout << "| Steps ahead | Unknowns | Constraints | Start | Median | 99 in 100 within | Worst | Iterations: median | Worst | Set-up |\n"
            << "|---|---|---|---|---|---|---|---|---|---|\n";
  bool first = true;
  for (std::size_t horizon : {10u, 20u, 40u, 80u}) {
    for (bool warm : {true, false}) {
      const Timing t = measure(horizon, warm);
      std::cout << std::fixed << std::setprecision(0) << "| " << horizon << " | " << t.unknowns << " | " << t.constraints << " | "
                << (warm ? "from the last plan" : "from nothing") << " | " << t.median_us << " us | " << t.p99_us << " us | " << t.worst_us << " us | "
                << t.median_iterations << " | " << t.worst_iterations << " | " << std::setprecision(2) << t.build_ms << " ms |\n";
      json << (first ? "" : ",\n") << "  {\"horizon\": " << horizon << ", \"unknowns\": " << t.unknowns << ", \"constraints\": " << t.constraints
           << ", \"warm\": " << (warm ? "true" : "false") << std::fixed << std::setprecision(1) << ", \"median_us\": " << t.median_us << ", \"p99_us\": "
           << t.p99_us << ", \"worst_us\": " << t.worst_us << ", \"median_iterations\": " << t.median_iterations << ", \"worst_iterations\": "
           << t.worst_iterations << ", \"build_ms\": " << std::setprecision(3) << t.build_ms << "}";
      first = false;
    }
  }
  json << "\n ]\n}\n";
  std::ofstream summary(folder + "/bench.json");
  if (!summary) {
    std::cerr << "cannot write to " << folder << ": does the folder exist?\n";
    return 1;
  }
  summary << json.str();
  return 0;
}
