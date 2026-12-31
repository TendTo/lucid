/**
 * @author Ernesto Casablanca
 * @author Oliver Schön
 * @copyright 2025 lucid
 * @licence BSD 3-Clause License
 * @file
 * GaussianKernel class.
 */
#pragma once

#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "lucid/lib/eigen.h"
#include "lucid/model/Kernel.h"

namespace lucid {

/**
 * RKHS Gaussian kernel.
 * Given a vector space @X and two vectors @f$ x_1, x_2 \in \mathcal{X} @f$, the Gaussian kernel is defined as
 * @f[
 * k(x_1, x_2) = \sigma_f^2 \exp\left(-\frac{1}{2} (x_1 - x_2)^T\Sigma(x_1 - x_2)\right)
 * @f]
 * where  @f$ \Sigma = \text{diag}( \sigma _l )^{-2} @f$.
 * Each dimension of the input space has its own length scale (i.e., @sigmal value).
 * If a single length scale is provided, it is used for all the dimensions
 * and expanded to a vector as soon as the dimension of the input space is known (see @ref set_input_dimension).
 * From then on, the length scale of each dimension is independent of the others.
 * If requested, the kernel can also compute the gradient of the kernel matrix with respect to @sigmal and @sigmaf.
 */
class GaussianKernel final : public Kernel {
 public:
  using Kernel::set;
  using Kernel::operator();
  /**
   * Construct a new GaussianKernel object with the given parameters.
   * If `sigma_l` contains a single element, the kernel can be applied to inputs of any dimension
   * until @ref set_input_dimension is called.
   * @pre `sigma_l` must contain at least one element all elements must be greater than 0
   * @param sigma_l @sigmal value
   * @param sigma_f @sigmaf value
   */
  explicit GaussianKernel(Vector sigma_l, double sigma_f = 1.0);
  /**
   * Construct a new GaussianKernel object with the same length scale for all dimensions.
   * @pre `sigma_l` must be greater than 0
   * @param sigma_l @sigmal value. It is equal for all dimensions.
   * @param sigma_f @sigmaf value
   */
  explicit GaussianKernel(double sigma_l = 1.0, double sigma_f = 1.0);

  /** @getter{@sigmaf value, kernel} */
  [[nodiscard]] Scalar sigma_f() const { return sigma_f_; }
  /**
   * Get read-only access to the @sigmal of the kernel.
   * If a single value was provided, the size of the vector is 1 until the input dimension is known,
   * i.e., until @ref set_input_dimension is called, usually by fitting an estimator.
   * @return @sigmal value(s) of the kernel
   */
  [[nodiscard]] const Vector& sigma_l() const { return sigma_l_; }

  [[nodiscard]] bool is_stationary() const override { return true; }
  [[nodiscard]] std::unique_ptr<Kernel> clone() const override;
  /**
   * If @sigmal contains a single value, expand it to a vector of size `dimension`, repeating the value.
   * Otherwise, nothing happens.
   * @pre `dimension` must be greater than 0
   * @param dimension dimension of the input space
   */
  void set_input_dimension(Dimension dimension) override;

  void set(Parameter parameter, double value) override;
  void set(Parameter parameter, const Vector& value) override;

  [[nodiscard]] std::string to_string() const override;

 private:
  Matrix apply_impl(ConstMatrixRef x1, ConstMatrixRef x2, std::vector<Matrix>* gradient) const override;
  [[nodiscard]] double get_d(Parameter parameter) const override;
  [[nodiscard]] const Vector& get_v(Parameter parameter) const override;

  Vector sigma_l_;         ///< @sigmal value. One per input dimension, or a single one if the dimension is unknown
  Vector log_parameters_;  ///< [ @sigmaf @sigmal ] value in log space
  double sigma_f_;         ///< @sigmaf value
};

using RadialBasisFunction = GaussianKernel;       ///< Alias for Gaussian kernel.
using SquaredExponentialKernel = GaussianKernel;  ///< Alias for Gaussian kernel.

std::ostream& operator<<(std::ostream& os, const GaussianKernel& kernel);

}  // namespace lucid

#ifdef LUCID_INCLUDE_FMT

#include "lucid/util/logging.h"

OSTREAM_FORMATTER(lucid::GaussianKernel)

#endif
