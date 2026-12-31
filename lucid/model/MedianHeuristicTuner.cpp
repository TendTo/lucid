/**
 * @author Ernesto Casablanca
 * @author Oliver Schön
 * @copyright 2025 lucid
 * @licence BSD 3-Clause License
 * @file
 */
#include "MedianHeuristicTuner.h"

#include <string>

#include "lucid/lib/eigen.h"
#include "lucid/model/Estimator.h"
#include "lucid/util/error.h"

namespace lucid {

void MedianHeuristicTuner::tune_impl(Estimator& estimator, ConstMatrixRef training_inputs,
                                     const OutputComputer& training_outputs) const {
  LUCID_CHECK_ARGUMENT_CMP(training_inputs.rows(), >, 1);
  Vector new_sigma_l{training_inputs.cols()};
  for (Index i = 0; i < training_inputs.cols(); ++i) {
    // Compute the pdist between all inputs for each dimension individually
    Vector dist = pdist(training_inputs.col(i));
    // Assign the median of the distances to the new sigma_l
    new_sigma_l(i) = median(dist);
  }
  estimator.set<Parameter::SIGMA_L>(new_sigma_l);
  estimator.consolidate(training_inputs, training_outputs(estimator, training_inputs));
}

std::string MedianHeuristicTuner::to_string() const { return "MedianHeuristicTuner( )"; }

std::ostream& operator<<(std::ostream& os, const MedianHeuristicTuner& tuner) { return os << tuner.to_string(); }

}  // namespace lucid
