#pragma once

/**
  Octopus - hyper-parameter tuning.

  Mirrors the Golddigger tuner: before spending time on the final training run,
  score candidate hyper-parameters with k-fold cross-validation and keep the best
  one. The search itself is a global optimiser (dlib's find_max_global) rather
  than a blind grid, so a modest call budget still explores the space well.

  What is tuned
  -------------
    * C        - the SVM regularisation strength.
    * epsilon  - the optimiser's stopping tolerance.

  Both span several orders of magnitude, and dlib automatically searches
  variables whose bounds span >= 1000x on a log scale, so the search is uniform
  in log space (which is what you want for C).

  What is *not* tuned
  -------------------
    * max_iterations - a compute budget, not a model-quality knob.
    * num_threads    - performance only.

  Objective
  ---------
    Primary   : mean out-of-fold accuracy (higher is better).
    Tie-break : mean out-of-fold log loss, weighted so tiny that it can only
                separate candidates whose accuracy is identical. This prefers
                better-calibrated probabilities without ever trading away a
                correct classification.

  The fold assignment is created once (seeded) and reused for every candidate,
  so all candidates are compared on exactly the same train/test splits.

  Reproducibility caveat: dlib's structural SVM (which backs the multiclass
  trainer) adapts parts of its work to measured wall-clock timings, so training
  the *same* candidate twice can produce slightly different weights. Scores can
  therefore jitter by a fraction of a percent between runs and a near-tie may be
  broken differently. Raising `folds` (and `maxCalls`) makes the estimate and the
  final choice more stable; `seed` fixes the fold split and the search seed.

  The tuner never trains the model that you deploy. Callers take `result.best`
  and run a normal `Model::train` on the full dataset afterwards.
*/

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "octopus/Model.h"
#include "octopus/Types.h"

namespace octopus
{
  /// Search space and budget for a tuning run.
  struct TuneParams
  {
    long folds = 3;                ///< cross-validation folds (>= 2)
    long maxCalls = 50;            ///< objective evaluations, including the default candidate
    std::size_t maxSamples = 5000; ///< cap on rows used while searching (0 = use all)
    uint32_t seed = 1234;          ///< RNG seed for subsampling and fold assignment

    bool autoCRange = true;        ///< derive the C range from the data
    double cMin = 1e-3;
    double cMax = 1e3;

    bool autoEpsilonRange = true;  ///< derive the epsilon range from the data
    double epsilonMin = 1e-6;
    double epsilonMax = 1e-2;

    unsigned long maxIterations = 10000;
    /// Threads used to train each fold. Defaults to 1: dlib's structural SVM
    /// adapts some of its accumulation to measured runtimes, so candidate scores
    /// can jitter slightly from run to run; fewer threads keeps that to the
    /// minimum (no scheduling effects on top of it).
    unsigned long numThreads = 1;
    bool verbose = false;
  };

  /// Outcome of a tuning run.
  struct TuneResult
  {
    TrainParams best;          ///< best candidate (C / epsilon); other fields come from TuneParams
    double cvAccuracy = 0.0;   ///< mean out-of-fold accuracy of `best`
    double cvLogLoss = 0.0;    ///< mean out-of-fold log loss of `best`
    std::size_t evaluations = 0;
    std::size_t samples = 0;   ///< labelled rows supplied
    std::size_t tuningSamples = 0; ///< rows actually used (after the maxSamples cap)
    long folds = 0;

    /// The ranges that were actually searched (after auto-derivation).
    double cMin = 0.0;
    double cMax = 0.0;
    double epsilonMin = 0.0;
    double epsilonMax = 0.0;
    bool cRangeAuto = true;
    bool epsilonRangeAuto = true;
  };

  /// Called after every candidate. `best` is the best result seen so far.
  using TuneProgress = std::function<void(const TuneResult &best,
                                          const TrainParams &candidate,
                                          std::size_t evaluation)>;

  /// Cross-validated hyper-parameter search.
  ///
  /// Throws std::runtime_error when the data is unusable (too few samples,
  /// fewer than two classes, folds that cannot be formed, ...).
  TuneResult tune(const std::vector<Sample> &samples,
                  const TuneParams &params = {},
                  const TuneProgress &progress = {});
} // namespace octopus
