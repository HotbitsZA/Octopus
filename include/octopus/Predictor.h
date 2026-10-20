#pragma once

/**
  Octopus - prediction post-processing.

  The model yields class probabilities. The predictor turns those into the
  primary 1/2/3 call and, optionally, a "hedge" when the top two classes are too
  close to separate confidently (the original Octopus expressed these as 12/13/23
  double-chance picks). This replaces the old hand-tuned bias hill-climb: any
  hedging decision is now driven purely by the model's own probabilities.
*/

#include <cstdint>
#include <string>

#include "octopus/Model.h"
#include "octopus/Types.h"

namespace octopus
{
  struct PredictionResult
  {
    uint8_t primary = 0;           ///< argmax: 1, 2 or 3
    std::array<double, 4> probs{}; ///< probs[k] for k in {1,2,3}
    std::string hedge;             ///< e.g. "12"; empty when confident
  };

  class Predictor
  {
  public:
    /// `hedgeMargin` <= 0 disables hedging. Otherwise, when the gap between the
    /// top two probabilities is <= hedgeMargin a two-way hedge is produced.
    explicit Predictor(const Model &model, double hedgeMargin = 0.0);

    PredictionResult predict(const FeatureVector &features) const;

    double hedgeMargin() const { return m_hedgeMargin; }

  private:
    const Model &m_model;
    double m_hedgeMargin;
  };
} // namespace octopus
