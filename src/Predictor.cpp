#include "octopus/Predictor.h"

#include <algorithm>
#include <array>
#include <vector>

namespace octopus
{
  Predictor::Predictor(const Model &model, double hedgeMargin)
      : m_model(model), m_hedgeMargin(hedgeMargin)
  {
  }

  PredictionResult Predictor::predict(const FeatureVector &features) const
  {
    const Prediction base = m_model.predict(features);

    PredictionResult result;
    result.primary = base.result;
    result.probs = base.probs;

    if (m_hedgeMargin > 0.0)
    {
      // Rank the three classes by probability and hedge when the top two are
      // within the configured margin.
      std::array<std::pair<double, int>, 3> ranked{{
          {base.probs[1], 1},
          {base.probs[2], 2},
          {base.probs[3], 3},
      }};
      std::sort(ranked.begin(), ranked.end(),
                [](const auto &a, const auto &b)
                { return a.first > b.first; });

      if ((ranked[0].first - ranked[1].first) <= m_hedgeMargin)
      {
        int lo = std::min(ranked[0].second, ranked[1].second);
        int hi = std::max(ranked[0].second, ranked[1].second);
        result.hedge = std::to_string(lo) + std::to_string(hi);
      }
    }
    return result;
  }
} // namespace octopus
