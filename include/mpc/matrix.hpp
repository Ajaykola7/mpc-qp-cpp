// Dense matrices and the few factorisations the solver needs. Small on purpose: the problems here have tens to a
// few hundred unknowns, where a plain row-major array and a Cholesky factorisation are all that is wanted.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mpc {

using Vector = std::vector<double>;

class Matrix {
 public:
  Matrix() = default;
  Matrix(std::size_t rows, std::size_t cols, double fill = 0.0) : rows_(rows), cols_(cols), data_(rows * cols, fill) {}

  static Matrix identity(std::size_t n) {
    Matrix out(n, n);
    for (std::size_t i = 0; i < n; ++i) out(i, i) = 1.0;
    return out;
  }

  static Matrix diagonal(const Vector& values) {
    Matrix out(values.size(), values.size());
    for (std::size_t i = 0; i < values.size(); ++i) out(i, i) = values[i];
    return out;
  }

  // Rows given as nested lists: Matrix::of({{1, 2}, {3, 4}}).
  static Matrix of(const std::vector<Vector>& rows) {
    Matrix out(rows.size(), rows.empty() ? 0 : rows[0].size());
    for (std::size_t i = 0; i < out.rows(); ++i) {
      if (rows[i].size() != out.cols()) throw std::invalid_argument("rows of different lengths");
      for (std::size_t j = 0; j < out.cols(); ++j) out(i, j) = rows[i][j];
    }
    return out;
  }

  std::size_t rows() const { return rows_; }
  std::size_t cols() const { return cols_; }
  double& operator()(std::size_t row, std::size_t col) { return data_[row * cols_ + col]; }
  double operator()(std::size_t row, std::size_t col) const { return data_[row * cols_ + col]; }

  Matrix transpose() const {
    Matrix out(cols_, rows_);
    for (std::size_t i = 0; i < rows_; ++i) {
      for (std::size_t j = 0; j < cols_; ++j) out(j, i) = (*this)(i, j);
    }
    return out;
  }

 private:
  std::size_t rows_ = 0, cols_ = 0;
  Vector data_;
};

inline Matrix operator*(const Matrix& a, const Matrix& b) {
  if (a.cols() != b.rows()) throw std::invalid_argument("matrix product: sizes do not match");
  Matrix out(a.rows(), b.cols());
  for (std::size_t i = 0; i < a.rows(); ++i) {
    for (std::size_t k = 0; k < a.cols(); ++k) {
      const double scale = a(i, k);
      if (scale == 0.0) continue;
      for (std::size_t j = 0; j < b.cols(); ++j) out(i, j) += scale * b(k, j);
    }
  }
  return out;
}

inline Vector operator*(const Matrix& a, const Vector& x) {
  if (a.cols() != x.size()) throw std::invalid_argument("matrix times vector: sizes do not match");
  Vector out(a.rows(), 0.0);
  for (std::size_t i = 0; i < a.rows(); ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < a.cols(); ++j) sum += a(i, j) * x[j];
    out[i] = sum;
  }
  return out;
}

// The transpose of a times y, without forming the transpose.
inline Vector transpose_times(const Matrix& a, const Vector& y) {
  if (a.rows() != y.size()) throw std::invalid_argument("transpose times vector: sizes do not match");
  Vector out(a.cols(), 0.0);
  for (std::size_t i = 0; i < a.rows(); ++i) {
    if (y[i] == 0.0) continue;
    for (std::size_t j = 0; j < a.cols(); ++j) out[j] += a(i, j) * y[i];
  }
  return out;
}

inline Matrix combine(const Matrix& a, double scale, const Matrix& b) {  // a + scale * b
  if (a.rows() != b.rows() || a.cols() != b.cols()) throw std::invalid_argument("matrix sum: sizes do not match");
  Matrix out(a.rows(), a.cols());
  for (std::size_t i = 0; i < a.rows(); ++i) {
    for (std::size_t j = 0; j < a.cols(); ++j) out(i, j) = a(i, j) + scale * b(i, j);
  }
  return out;
}

inline Matrix operator+(const Matrix& a, const Matrix& b) { return combine(a, 1.0, b); }
inline Matrix operator-(const Matrix& a, const Matrix& b) { return combine(a, -1.0, b); }
inline Matrix operator*(double scale, const Matrix& a) { return combine(Matrix(a.rows(), a.cols()), scale, a); }

inline Vector combine(const Vector& a, double scale, const Vector& b) {  // a + scale * b
  if (a.size() != b.size()) throw std::invalid_argument("vector sum: sizes do not match");
  Vector out(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + scale * b[i];
  return out;
}

inline double dot(const Vector& a, const Vector& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

inline double largest(const Vector& a) {  // the infinity norm
  double out = 0.0;
  for (double value : a) out = std::max(out, std::abs(value));
  return out;
}

// A = L L^T for a symmetric positive definite matrix; throws if it is not one.
class Cholesky {
 public:
  Cholesky() = default;
  explicit Cholesky(const Matrix& a) : lower_(a.rows(), a.rows()) {
    if (a.rows() != a.cols()) throw std::invalid_argument("Cholesky: the matrix is not square");
    const std::size_t n = a.rows();
    for (std::size_t j = 0; j < n; ++j) {
      double pivot = a(j, j);
      for (std::size_t k = 0; k < j; ++k) pivot -= lower_(j, k) * lower_(j, k);
      if (!(pivot > 0.0)) throw std::domain_error("Cholesky: the matrix is not positive definite");
      lower_(j, j) = std::sqrt(pivot);
      for (std::size_t i = j + 1; i < n; ++i) {
        double sum = a(i, j);
        for (std::size_t k = 0; k < j; ++k) sum -= lower_(i, k) * lower_(j, k);
        lower_(i, j) = sum / lower_(j, j);
      }
    }
  }

  void solve_in_place(Vector& b) const {
    const std::size_t n = lower_.rows();
    if (b.size() != n) throw std::invalid_argument("Cholesky solve: sizes do not match");
    for (std::size_t i = 0; i < n; ++i) {
      double sum = b[i];
      for (std::size_t k = 0; k < i; ++k) sum -= lower_(i, k) * b[k];
      b[i] = sum / lower_(i, i);
    }
    for (std::size_t i = n; i-- > 0;) {
      double sum = b[i];
      for (std::size_t k = i + 1; k < n; ++k) sum -= lower_(k, i) * b[k];
      b[i] = sum / lower_(i, i);
    }
  }

  Vector solve(Vector b) const {
    solve_in_place(b);
    return b;
  }

  const Matrix& lower() const { return lower_; }

 private:
  Matrix lower_;
};

// Solves a x = b for any square a that is not singular: Gaussian elimination with row exchanges.
inline Vector solve(Matrix a, Vector b) {
  const std::size_t n = a.rows();
  if (a.cols() != n || b.size() != n) throw std::invalid_argument("solve: sizes do not match");
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t best = col;
    for (std::size_t row = col + 1; row < n; ++row) {
      if (std::abs(a(row, col)) > std::abs(a(best, col))) best = row;
    }
    if (std::abs(a(best, col)) < 1e-13) throw std::domain_error("solve: the matrix is singular");
    if (best != col) {
      for (std::size_t j = 0; j < n; ++j) std::swap(a(col, j), a(best, j));
      std::swap(b[col], b[best]);
    }
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a(row, col) / a(col, col);
      if (factor == 0.0) continue;
      for (std::size_t j = col; j < n; ++j) a(row, j) -= factor * a(col, j);
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    double sum = b[i];
    for (std::size_t j = i + 1; j < n; ++j) sum -= a(i, j) * b[j];
    b[i] = sum / a(i, i);
  }
  return b;
}

// The matrix exponential, by halving the matrix until it is small, summing the series, and squaring back up.
inline Matrix expm(const Matrix& a) {
  if (a.rows() != a.cols()) throw std::invalid_argument("expm: the matrix is not square");
  double size = 0.0;
  for (std::size_t i = 0; i < a.rows(); ++i) {
    double row = 0.0;
    for (std::size_t j = 0; j < a.cols(); ++j) row += std::abs(a(i, j));
    size = std::max(size, row);
  }
  int halvings = 0;
  while (size > 0.25) {
    size *= 0.5;
    ++halvings;
  }
  const Matrix scaled = std::ldexp(1.0, -halvings) * a;
  Matrix out = Matrix::identity(a.rows()), term = Matrix::identity(a.rows());
  for (int k = 1; k <= 18; ++k) {
    term = (1.0 / k) * (term * scaled);
    out = out + term;
  }
  for (int k = 0; k < halvings; ++k) out = out * out;
  return out;
}

}  // namespace mpc
