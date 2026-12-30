/**
 * @author Ernesto Casablanca
 * @author Oliver Schön
 * @copyright 2025 lucid
 * @licence BSD 3-Clause License
 * @file
 * CrossValidator class.
 */
#include "lucid/model/CrossValidator.h"

#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "lucid/util/Stats.h"
#include "lucid/util/Timer.h"
#include "lucid/util/error.h"
#include "lucid/util/logging.h"

namespace lucid {

double CrossValidator::fit(Estimator& estimator, ConstMatrixRef training_inputs, ConstMatrixRef training_outputs,
                           const Tuner* tuner, const scorer::Scorer& scorer) const {
  LUCID_TRACE_FMT("({}, {}, {}, {}, {})", estimator, LUCID_FORMAT_MATRIX(training_inputs),
                  LUCID_FORMAT_MATRIX(training_outputs), tuner == nullptr ? "no_tuner" : "with_tuner",
                  scorer == nullptr ? "default_scorer" : "custom_scorer");
  LUCID_CHECK_ARGUMENT_EQ(training_inputs.rows(), training_outputs.rows());
  TimerGuard tg{Stats::Scoped::top() ? &Stats::Scoped::top()->value().cross_validation_timer : nullptr};

  std::unique_ptr<Estimator> best_estimator;
  std::size_t best_fold = 0;
  double best_score = -std::numeric_limits<double>::infinity();

  const auto [train_folds, val_folds] = compute_folds(training_inputs);
  for (std::size_t i = 0; i < train_folds.size(); ++i) {
    LUCID_DEBUG_FMT("Cross validation progress {}/{}", i + 1, train_folds.size());
    std::unique_ptr<Estimator> current_estimator{estimator.clone()};

    auto train_inputs{training_inputs(train_folds[i], Eigen::placeholders::all)};
    auto train_outputs{training_outputs(train_folds[i], Eigen::placeholders::all)};
    auto val_inputs{training_inputs(val_folds[i], Eigen::placeholders::all)};
    auto val_outputs{training_outputs(val_folds[i], Eigen::placeholders::all)};

    try {
      // If no tuner is provided, the estimator will use its own (if any)
      if (tuner) {
        current_estimator->fit(train_inputs, train_outputs, *tuner);
      } else {
        current_estimator->fit(train_inputs, train_outputs);
      }
    } catch (const std::runtime_error& e) {
      LUCID_ERROR_FMT("Tuning failed: {}", e.what());
      continue;
    }

    const double new_score = scorer == nullptr ? current_estimator->score(val_inputs, val_outputs)
                                               : scorer(*current_estimator, val_inputs, val_outputs);
    if (new_score > best_score) {
      LUCID_DEBUG_FMT("New best score: {} > {}", new_score, best_score);
      LUCID_TRACE_FMT("New best estimator: {}", *current_estimator);
      best_score = new_score;
      best_fold = i;
      best_estimator = std::move(current_estimator);
    }
  }

  if (best_estimator) {  // If at least one fold succeeded
    // Copy the best hyperparameters, then refit on the same training fold to reproduce the best model.
    // A plain base-class assignment would slice the object, leaving the derived state (e.g., the coefficients)
    // untouched and overwriting the estimator's own tuner.
    estimator.load(*best_estimator);
    estimator.consolidate(training_inputs(train_folds[best_fold], Eigen::placeholders::all),
                          training_outputs(train_folds[best_fold], Eigen::placeholders::all));
  }
  LUCID_TRACE_FMT("=> {} produced by {}", best_score, estimator);
  return best_score;
}

double CrossValidator::fit(Estimator& estimator, ConstMatrixRef training_inputs, ConstMatrixRef training_outputs,
                           const scorer::Scorer& scorer) const {
  return fit(estimator, training_inputs, training_outputs, nullptr, scorer);
}

double CrossValidator::fit(Estimator& estimator, ConstMatrixRef training_inputs, ConstMatrixRef training_outputs,
                           const Tuner& tuner, const scorer::Scorer& scorer) const {
  return fit(estimator, training_inputs, training_outputs, &tuner, scorer);
}

std::vector<double> CrossValidator::score(const Estimator& estimator, ConstMatrixRef inputs, ConstMatrixRef outputs,
                                          const scorer::Scorer& scorer) const {
  LUCID_TRACE_FMT("({}, {}, {}, {})", estimator, LUCID_FORMAT_MATRIX(inputs), LUCID_FORMAT_MATRIX(outputs),
                  scorer == nullptr ? "default_scorer" : "custom_scorer");

  const std::unique_ptr<Estimator> estimator_copy{estimator.clone()};
  std::vector<double> scores;
  const auto [train_folds, val_folds] = compute_folds(inputs);
  scores.reserve(train_folds.size());

  for (std::size_t i = 0; i < train_folds.size(); ++i) {
    LUCID_DEBUG_FMT("Cross validation scoring progress {}/{}", i + 1, train_folds.size());

    auto train_inputs{inputs(train_folds[i], Eigen::placeholders::all)};
    auto train_outputs{outputs(train_folds[i], Eigen::placeholders::all)};
    auto val_inputs{inputs(val_folds[i], Eigen::placeholders::all)};
    auto val_outputs{outputs(val_folds[i], Eigen::placeholders::all)};

    estimator_copy->consolidate(train_inputs, train_outputs);

    const double new_score = scorer == nullptr ? estimator_copy->score(val_inputs, val_outputs)
                                               : scorer(*estimator_copy, val_inputs, val_outputs);
    scores.push_back(new_score);
  }

  LUCID_TRACE_FMT("=> {}", scores);
  return scores;
}

std::string CrossValidator::to_string() const { return "CrossValidator( )"; }

std::ostream& operator<<(std::ostream& os, const CrossValidator& cv) { return os << cv.to_string(); }

}  // namespace lucid
