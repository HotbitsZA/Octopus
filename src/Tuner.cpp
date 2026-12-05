#include "octopus/Tuner.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include <dlib/global_optimization.h>

#include "octopus/Log.h"

namespace octopus
{
  namespace
  {
    // Log loss is only a tie-breaker: accuracies are separated by at least
    // 1/nTest, and this weight is far smaller than that, so a candidate can
    // never win by log loss alone.
    constexpr double kLogLossTieBreak = 1e-6;

    // A candidate whose training blows up is scored below every real result.
    constexpr double kFailedCandidate = -1e9;

    /// Restore the process-wide log level on scope exit.
    struct ScopedLogLevel
    {
      log::Level saved;
      explicit ScopedLogLevel(log::Level level) : saved(log::level()) { log::setLevel(level); }
      ~ScopedLogLevel() { log::setLevel(saved); }
      ScopedLogLevel(const ScopedLogLevel &) = delete;
      ScopedLogLevel &operator=(const ScopedLogLevel &) = delete;
    };

    struct Fold
    {
      std::vector<Sample> train;
      std::vector<Sample> test;
    };

    std::size_t countClasses(const std::vector<Sample> &samples)
    {
      bool seen[4] = {false, false, false, false};
      std::size_t n = 0;
      for (const auto &s : samples)
      {
        if (isOutcome(s.result) && !seen[s.result])
        {
          seen[s.result] = true;
          ++n;
        }
      }
      return n;
    }

    /// Mean squared norm of the *standardised* features. After per-feature
    /// standardisation every non-constant feature contributes exactly 1, so the
    /// result is roughly the number of informative features. It is used to scale
    /// the automatically chosen search ranges. Only the model input counts: the
    /// team ids are not features the SVM sees.
    double standardisedMeanSquaredNorm(const std::vector<Sample> &samples)
    {
      if (samples.empty())
        return (double)kModelFeatureCount;

      std::array<double, kBaseModelFeatureCount> mean{};
      std::array<double, kBaseModelFeatureCount> var{};
      for (const auto &s : samples)
      {
        const ModelFeatureVector x = toModelFeatures(s.features);
        for (std::size_t j = 0; j < kBaseModelFeatureCount; ++j)
          mean[j] += x[j];
      }
      for (double &m : mean)
        m /= (double)samples.size();

      for (const auto &s : samples)
      {
        const ModelFeatureVector x = toModelFeatures(s.features);
        for (std::size_t j = 0; j < kBaseModelFeatureCount; ++j)
        {
          const double d = x[j] - mean[j];
          var[j] += d * d;
        }
      }

      double nnz = 0.0;
      for (double v : var)
        if (v > 1e-12)
          nnz += 1.0;
      // Elo is an additional varying input for non-empty real match histories.
      if (samples.size() > 1)
        nnz += 1.0;
      return std::max(nnz, 1.0);
    }

    struct Range
    {
      double lo = 0.0;
      double hi = 0.0;
    };

    /// C acts on standardised features, so the useful scale is inversely related
    /// to the feature norm. Search six orders of magnitude around that centre.
    Range autoCRange(const std::vector<Sample> &samples)
    {
      const double centre = 1.0 / standardisedMeanSquaredNorm(samples);
      Range r;
      r.lo = std::max(centre / 1e3, 1e-4);
      r.hi = std::min(std::max(centre * 1e3, r.lo * 1e3), 1e4);
      return r;
    }

    /// epsilon is the optimiser's stopping tolerance; tie it to the same scale so
    /// it is neither absurdly tight nor so loose that training stops immediately.
    Range autoEpsilonRange(const std::vector<Sample> &samples)
    {
      const double norm = standardisedMeanSquaredNorm(samples);
      const double hi = std::min(std::max(1e-3 * norm, 1e-5), 1e-1);
      Range r;
      r.lo = hi / 1e4;
      r.hi = hi;
      return r;
    }

    std::vector<Sample> subsample(const std::vector<Sample> &samples,
                                  std::size_t cap, uint32_t seed)
    {
      if (cap == 0 || samples.size() <= cap)
        return samples;

      std::vector<std::size_t> idx(samples.size());
      std::iota(idx.begin(), idx.end(), (std::size_t)0);
      std::shuffle(idx.begin(), idx.end(), std::mt19937(seed));

      std::vector<Sample> out;
      out.reserve(cap);
      for (std::size_t i = 0; i < cap; ++i)
        out.push_back(samples[idx[i]]);
      return out;
    }

    std::vector<Fold> makeFolds(const std::vector<Sample> &samples, long folds, uint32_t seed)
    {
      std::vector<std::size_t> order(samples.size());
      std::iota(order.begin(), order.end(), (std::size_t)0);
      std::shuffle(order.begin(), order.end(), std::mt19937(seed));

      // Deal the shuffled indices round-robin so the folds are evenly sized.
      std::vector<std::vector<std::size_t>> testIdx((std::size_t)folds);
      for (std::size_t i = 0; i < order.size(); ++i)
        testIdx[i % (std::size_t)folds].push_back(order[i]);

      std::vector<Fold> out((std::size_t)folds);
      for (long f = 0; f < folds; ++f)
      {
        out[(std::size_t)f].test.reserve(testIdx[(std::size_t)f].size());
        for (std::size_t i : testIdx[(std::size_t)f])
          out[(std::size_t)f].test.push_back(samples[i]);

        for (long g = 0; g < folds; ++g)
        {
          if (g == f)
            continue;
          for (std::size_t i : testIdx[(std::size_t)g])
            out[(std::size_t)f].train.push_back(samples[i]);
        }
      }
      return out;
    }
  } // namespace

  TuneResult tune(const std::vector<Sample> &samples, const TuneParams &params,
                  const TuneProgress &progress)
  {
    if (samples.size() < 2)
      throw std::runtime_error("tune: need at least two labelled samples");
    for (const auto &s : samples)
      if (!isOutcome(s.result))
        throw std::runtime_error("tune: a sample has an invalid result code (expected 1, 2 or 3)");

    const std::size_t classCount = countClasses(samples);
    if (classCount < 2)
      throw std::runtime_error("tune: need at least two outcome classes");

    long folds = std::max(2L, params.folds);
    const long maxFolds = std::max(2L, (long)(samples.size() / 2));
    folds = std::min(folds, maxFolds);

    const std::vector<Sample> tuningSamples = subsample(samples, params.maxSamples, params.seed);
    if (tuningSamples.size() < (std::size_t)folds * 2)
      throw std::runtime_error("tune: not enough samples for " + std::to_string(folds) + " folds");

    const std::vector<Fold> foldsData = makeFolds(tuningSamples, folds, params.seed + 1u);
    for (std::size_t f = 0; f < foldsData.size(); ++f)
    {
      if (foldsData[f].train.empty() || foldsData[f].test.empty())
        throw std::runtime_error("tune: fold " + std::to_string(f) + " is empty");
      if (countClasses(foldsData[f].train) < 2)
        throw std::runtime_error("tune: fold " + std::to_string(f) +
                                 " has fewer than two classes in its training part");
    }

    const Range cRange = params.autoCRange
                             ? autoCRange(tuningSamples)
                             : Range{params.cMin, params.cMax};
    const Range epsRange = params.autoEpsilonRange
                               ? autoEpsilonRange(tuningSamples)
                               : Range{params.epsilonMin, params.epsilonMax};

    if (!(cRange.lo > 0.0) || !(cRange.hi > cRange.lo))
      throw std::runtime_error("tune: C range must satisfy 0 < min < max");
    if (!(epsRange.lo > 0.0) || !(epsRange.hi > epsRange.lo))
      throw std::runtime_error("tune: epsilon range must satisfy 0 < min < max");

    TrainParams base;
    base.maxIterations = params.maxIterations;
    base.numThreads = params.numThreads;
    base.verbose = params.verbose;

    TuneResult result;
    result.samples = samples.size();
    result.tuningSamples = tuningSamples.size();
    result.folds = folds;
    result.cMin = cRange.lo;
    result.cMax = cRange.hi;
    result.epsilonMin = epsRange.lo;
    result.epsilonMax = epsRange.hi;
    result.cRangeAuto = params.autoCRange;
    result.epsilonRangeAuto = params.autoEpsilonRange;

    // Keep the per-fold "trained" log lines out of the progress output unless the
    // caller explicitly asked for verbose logging.
    ScopedLogLevel quiet(params.verbose ? log::level() : log::Level::Warn);

    std::size_t evaluations = 0;
    double bestValue = -std::numeric_limits<double>::infinity();
    TrainParams best = base;
    double bestAccuracy = 0.0;
    double bestLogLoss = 0.0;

    auto snapshot = [&]()
    {
      TuneResult r = result;
      r.best = best;
      r.cvAccuracy = bestAccuracy;
      r.cvLogLoss = bestLogLoss;
      r.evaluations = evaluations;
      return r;
    };

    auto objective = [&](double c, double epsilon) -> double
    {
      TrainParams candidate = base;
      // Keep the candidate inside the declared search space; the optimiser can
      // land a floating-point ulp outside it when it maps back from log space.
      candidate.c = std::min(std::max(c, cRange.lo), cRange.hi);
      candidate.epsilon = std::min(std::max(epsilon, epsRange.lo), epsRange.hi);

      std::size_t correct = 0;
      std::size_t total = 0;
      double logLoss = 0.0;

      try
      {
        for (const auto &fold : foldsData)
        {
          Model model;
          model.train(fold.train, candidate);
          for (const auto &s : fold.test)
          {
            const Prediction p = model.predict(s.features);
            ++total;
            if (p.result == s.result)
              ++correct;
            logLoss -= std::log(std::max(p.probs[s.result], 1e-12));
          }
        }
      }
      catch (const std::exception &ex)
      {
        // A candidate can fail on a fold (degenerate solution, ...). Score it
        // below everything else and let the optimiser move on.
        log::debug(std::string("tune: candidate rejected: ") + ex.what());
        return kFailedCandidate;
      }

      if (total == 0)
        return kFailedCandidate;

      const double accuracy = (double)correct / (double)total;
      const double meanLogLoss = logLoss / (double)total;
      const double value = accuracy - kLogLossTieBreak * (meanLogLoss / std::log(3.0));

      ++evaluations;
      if (value > bestValue)
      {
        bestValue = value;
        best = candidate;
        bestAccuracy = accuracy;
        bestLogLoss = meanLogLoss;
      }
      if (progress)
        progress(snapshot(), candidate, evaluations);

      log::debug("tune: C=" + std::to_string(c) + " epsilon=" + std::to_string(epsilon) +
                 " -> cv accuracy=" + std::to_string(accuracy) +
                 " logloss=" + std::to_string(meanLogLoss));
      return value;
    };

    // Seed the search with the library defaults (clamped into the chosen range)
    // so the result is never worse than training with the standard parameters.
    const double defaultC = std::min(std::max(base.c, cRange.lo), cRange.hi);
    const double defaultEpsilon = std::min(std::max(base.epsilon, epsRange.lo), epsRange.hi);
    objective(defaultC, defaultEpsilon);

    const long remaining = std::max(0L, std::max(1L, params.maxCalls) - 1);
    if (remaining > 0)
    {
      // Search in log10 space so both parameters are explored uniformly across
      // their magnitudes. We drive global_function_search directly (rather than
      // find_max_global) for two reasons: it can be seeded, and find_max_global
      // adapts its sampling to measured runtimes, which makes the result depend
      // on the machine rather than just on the data.
      dlib::matrix<double, 0, 1> lower(2);
      dlib::matrix<double, 0, 1> upper(2);
      lower(0) = std::log10(cRange.lo);
      upper(0) = std::log10(cRange.hi);
      lower(1) = std::log10(epsRange.lo);
      upper(1) = std::log10(epsRange.hi);

      dlib::global_function_search search({dlib::function_spec(lower, upper)});
      search.set_seed((std::time_t)params.seed);

      for (long i = 0; i < remaining; ++i)
      {
        dlib::function_evaluation_request request = search.get_next_x();
        const dlib::matrix<double, 0, 1> &x = request.x();
        const double c = std::pow(10.0, x(0));
        const double epsilon = std::pow(10.0, x(1));
        request.set(objective(c, epsilon));
      }
    }

    if (!std::isfinite(bestValue))
      throw std::runtime_error("tune: every candidate failed to train");

    result.best = best;
    result.cvAccuracy = bestAccuracy;
    result.cvLogLoss = bestLogLoss;
    result.evaluations = evaluations;
    return result;
  }
} // namespace octopus
