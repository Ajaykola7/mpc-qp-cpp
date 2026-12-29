// A very small test harness: no dependencies, one binary, non-zero exit on failure.
#pragma once

#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace check {

struct Failure {
  std::string message;
};

inline int& failures_in_current_test() {
  static int count = 0;
  return count;
}

inline void report(const char* file, int line, const std::string& message) {
  ++failures_in_current_test();
  std::cerr << "    " << file << ":" << line << ": " << message << "\n";
}

struct Registry {
  std::vector<std::pair<std::string, std::function<void()>>> tests;
  static Registry& instance() {
    static Registry registry;
    return registry;
  }
};

struct Registrar {
  Registrar(const std::string& name, std::function<void()> body) {
    Registry::instance().tests.emplace_back(name, std::move(body));
  }
};

inline int run_all() {
  int failed = 0;
  for (const auto& test : Registry::instance().tests) {
    failures_in_current_test() = 0;
    try {
      test.second();
    } catch (const std::exception& error) {
      report("(exception)", 0, error.what());
    } catch (...) {
      report("(exception)", 0, "unknown exception");
    }
    const bool ok = failures_in_current_test() == 0;
    std::cout << (ok ? "  ok    " : "  FAIL  ") << test.first << "\n";
    if (!ok) ++failed;
  }
  const std::size_t total = Registry::instance().tests.size();
  std::cout << "\n" << (total - static_cast<std::size_t>(failed)) << " of " << total << " tests passed\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace check

#define TEST(name)                                                    \
  static void test_##name();                                          \
  static const check::Registrar registrar_##name(#name, test_##name); \
  static void test_##name()

#define CHECK(condition)                                                           \
  do {                                                                             \
    if (!(condition)) check::report(__FILE__, __LINE__, "CHECK(" #condition ")");  \
  } while (false)

#define CHECK_NEAR(a, b, tolerance)                                                      \
  do {                                                                                   \
    const double check_a = (a);                                                          \
    const double check_b = (b);                                                          \
    if (!(std::abs(check_a - check_b) <= (tolerance))) {                                 \
      check::report(__FILE__, __LINE__,                                                  \
                    "CHECK_NEAR(" #a ", " #b "): " + std::to_string(check_a) + " vs " +  \
                        std::to_string(check_b));                                        \
    }                                                                                    \
  } while (false)

#define CHECK_THROWS(expression)                                                          \
  do {                                                                                    \
    bool check_threw = false;                                                             \
    try {                                                                                 \
      (void)(expression);                                                                 \
    } catch (...) {                                                                       \
      check_threw = true;                                                                 \
    }                                                                                     \
    if (!check_threw) check::report(__FILE__, __LINE__, "CHECK_THROWS(" #expression ")"); \
  } while (false)
