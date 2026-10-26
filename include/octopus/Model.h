#pragma once

/**
  Octopus - the learned model.

  Wraps dlib's multiclass linear SVM (svm_multiclass_linear_trainer over a
  linear_kernel) around the fixture's *model* vector - the five non-team
  features (home position, home odds, draw odds, away odds, away position).

  Why not the team ids: an id is a label, not a quantity. Feeding it to a linear
  model would assert that team 7 is "more" than team 6 and "twice" team 3, which
  is meaningless and adds noise. The ids stay in the fixture record (files, API,
  UI) so the teams involved remain known; Model::train / Model::predict drop them
  via toModelFeatures().

  Why a linear SVM: the feature space is small (5 dims), the dataset is modest,
  and a linear multiclass SVM trains quickly, is deterministic, and produces
  per-class decision values that convert cleanly to probabilities via softmax.

  Feature scaling: the raw features live on very different scales (league
  positions are small integers; decimal odds range roughly 1..20+). The model
  therefore stores a per-feature standardisation (mean / std-dev) that is fitted
  on the training set and applied at prediction time. The parameters are
  serialised alongside the SVM so `predict` needs only the model file.
*/

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <dlib/matrix.h>
#include <dlib/svm.h>

#include "octopus/Types.h"

namespace octopus
{
  /// Trainer hyper-parameters.
  struct TrainParams
  {
    double c = 1.0;         ///< SVM C (regularisation).
    double epsilon = 0.001; ///< Stopping tolerance.
    unsigned long maxIterations = 10000;
    unsigned long numThreads = 4;
    bool verbose = false;
  };

  /// A single prediction with the underlying class probabilities.
  struct Prediction
  {
    uint8_t result = 0;            ///< argmax class: 1, 2 or 3
    std::array<double, 4> probs{}; ///< probs[k] for k in {1,2,3}
  };

  class Model
  {
  public:
    using sample_type = dlib::matrix<double, 0, 1>;
    using kernel_type = dlib::linear_kernel<sample_type>;
    using trainer_type = dlib::svm_multiclass_linear_trainer<kernel_type, unsigned long>;
    using df_type = trainer_type::trained_function_type;

    Model() = default;

    /// Fit the model. Requires at least two samples and two distinct classes.
    void train(const std::vector<Sample> &samples, const TrainParams &params = {});

    /// Predict the outcome of one fixture. `features` is the full fixture
    /// record; the team ids are ignored.
    Prediction predict(const FeatureVector &features) const;

    /// Persist / restore. Throws std::runtime_error on I/O or format errors.
    void save(const std::string &path) const;
    static Model load(const std::string &path);

    bool trained() const { return m_trained; }

    /// Exposed for diagnostics/tests.
    const dlib::matrix<double, 0, 1> &means() const { return m_mean; }
    const dlib::matrix<double, 0, 1> &invStds() const { return m_invStd; }
    const df_type &decisionFunction() const { return m_df; }

  private:
    /// Map a full fixture record onto the model's 5-dimensional input and
    /// standardise it. Team ids are dropped here.
    sample_type toSample(const FeatureVector &features) const;
    std::array<double, 4> probabilities(const sample_type &x) const;
    void fitNormalizer(const std::vector<Sample> &samples);

    df_type m_df;
    dlib::matrix<double, 0, 1> m_mean;
    dlib::matrix<double, 0, 1> m_invStd;
    bool m_trained = false;
  };

  /// Aggregate accuracy result.
  struct EvalResult
  {
    std::size_t total = 0;
    std::size_t correct = 0;
    /// confusion[actual][predicted], indices 1..3.
    std::array<std::array<std::size_t, 4>, 4> confusion{};
    double accuracy() const { return total ? (double)correct / (double)total : 0.0; }
  };

  /// Score a model over a labelled set.
  EvalResult evaluate(const Model &model, const std::vector<Sample> &samples);
} // namespace octopus
