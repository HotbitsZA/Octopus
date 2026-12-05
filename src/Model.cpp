#include "octopus/Model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

#include <dlib/serialize.h>

#include "octopus/Log.h"

namespace octopus
{
  namespace
  {
    // Version 4 adds rolling form and probability calibration state.
    constexpr uint32_t kMagic = 0x4F435450u; // "OCTP"
    constexpr uint32_t kVersion = 4u;

    // Below this standard deviation a feature is treated as constant and left
    // unscaled, which avoids dividing by ~0.
    constexpr double kMinStdDev = 1e-8;
    constexpr double kInitialRating = 1500.0;
    constexpr double kEloK = 20.0;
    constexpr std::size_t kFormWindow = 5;

    int teamKey(double id) { return (int)std::llround(id); }
    double rating(const std::map<int, double> &ratings, int team)
    {
      const auto it = ratings.find(team);
      return it == ratings.end() ? kInitialRating : it->second;
    }
    double expectedScore(double difference)
    {
      return 1.0 / (1.0 + std::pow(10.0, -difference / 400.0));
    }
    double recentForm(const std::map<int, std::vector<double>> &form, int team)
    {
      const auto it = form.find(team);
      if (it == form.end() || it->second.empty())
        return 1.5;
      double points = 0.0;
      for (double value : it->second)
        points += value;
      return points / (double)it->second.size();
    }
    void addFormResult(std::map<int, std::vector<double>> &form, int team, double points)
    {
      auto &history = form[team];
      if (history.size() == kFormWindow)
        history.erase(history.begin());
      history.push_back(points);
    }
  } // namespace

  void Model::fitNormalizer(const std::vector<Sample> &samples)
  {
    m_mean.set_size(kModelFeatureCount);
    m_invStd.set_size(kModelFeatureCount);

    std::vector<std::array<double, kModelFeatureCount>> inputs;
    inputs.reserve(samples.size());
    std::map<int, double> ratings;
    std::map<int, std::vector<double>> form;
    for (const auto &s : samples)
    {
      const auto base = toModelFeatures(s.features);
      std::array<double, kModelFeatureCount> x{};
      std::copy(base.begin(), base.end(), x.begin());
      const int home = teamKey(s.features[kHomeTeam]);
      const int away = teamKey(s.features[kAwayTeam]);
      x[kBaseModelFeatureCount] = rating(ratings, home) - rating(ratings, away);
      x[kBaseModelFeatureCount + 1] = recentForm(form, home) - recentForm(form, away);
      inputs.push_back(x);
      const double actual = (s.result == (uint8_t)Outcome::Home) ? 1.0 :
                            (s.result == (uint8_t)Outcome::Away) ? 0.0 : 0.5;
      const double change = kEloK * (actual - expectedScore(x[kBaseModelFeatureCount]));
      ratings[home] = rating(ratings, home) + change;
      ratings[away] = rating(ratings, away) - change;
      const double homePoints = s.result == (uint8_t)Outcome::Home ? 3.0 :
                                s.result == (uint8_t)Outcome::Draw ? 1.0 : 0.0;
      const double awayPoints = s.result == (uint8_t)Outcome::Away ? 3.0 :
                                s.result == (uint8_t)Outcome::Draw ? 1.0 : 0.0;
      addFormResult(form, home, homePoints);
      addFormResult(form, away, awayPoints);
    }

    for (std::size_t j = 0; j < kModelFeatureCount; ++j)
    {
      double sum = 0.0;
      for (const auto &x : inputs)
        sum += x[j];
      const double mean = sum / (double)inputs.size();

      double var = 0.0;
      for (const auto &x : inputs)
      {
        const double d = x[j] - mean;
        var += d * d;
      }
      var /= (inputs.size() > 1) ? (double)(inputs.size() - 1) : 1.0;

      double sd = std::sqrt(std::max(var, 0.0));
      if (sd < kMinStdDev)
        sd = 1.0;

      m_mean(j) = mean;
      m_invStd(j) = 1.0 / sd;
    }
  }

  Model::sample_type Model::toSample(const FeatureVector &features) const
  {
    return toSample(features, rating(m_teamRatings, teamKey(features[kHomeTeam])) -
                                  rating(m_teamRatings, teamKey(features[kAwayTeam])),
                    recentForm(m_recentPoints, teamKey(features[kHomeTeam])) -
                        recentForm(m_recentPoints, teamKey(features[kAwayTeam])));
  }

  Model::sample_type Model::toSample(const FeatureVector &features, double eloDifference,
                                     double formDifference) const
  {
    if (m_mean.size() != (long)kModelFeatureCount || m_invStd.size() != (long)kModelFeatureCount)
      throw std::runtime_error("Model: normaliser does not match the 7-feature model input");

    // Raw team ids are used only to look up the Elo difference.
    const ModelFeatureVector modelFeatures = toModelFeatures(features);
    sample_type x(kModelFeatureCount);
    for (std::size_t j = 0; j < kModelFeatureCount; ++j)
    {
      const double raw = j < kBaseModelFeatureCount ? modelFeatures[j] :
                         j == kBaseModelFeatureCount ? eloDifference : formDifference;
      x(j) = (raw - m_mean(j)) * m_invStd(j);
    }
    return x;
  }

  void Model::train(const std::vector<Sample> &samples, const TrainParams &params)
  {
    if (samples.size() < 2)
      throw std::runtime_error("Model::train: need at least two samples");

    std::vector<sample_type> xs;
    std::vector<unsigned long> ys;
    xs.reserve(samples.size());
    ys.reserve(samples.size());

    fitNormalizer(samples);

    // Keep each match's pre-result rating difference for its training input.
    std::vector<std::pair<double, double>> preMatchDiffs;
    preMatchDiffs.reserve(samples.size());
    m_teamRatings.clear();
    m_recentPoints.clear();
    m_temperature = 1.0;
    for (const auto &s : samples)
    {
      const int home = teamKey(s.features[kHomeTeam]);
      const int away = teamKey(s.features[kAwayTeam]);
      const double gap = rating(m_teamRatings, home) - rating(m_teamRatings, away);
      const double formGap = recentForm(m_recentPoints, home) - recentForm(m_recentPoints, away);
      preMatchDiffs.emplace_back(gap, formGap);
      observe(s.features, s.result);
    }

    for (std::size_t i = 0; i < samples.size(); ++i)
    {
      const auto &s = samples[i];
      if (!isOutcome(s.result))
        throw std::runtime_error("Model::train: sample has invalid result code");
      xs.push_back(toSample(s.features, preMatchDiffs[i].first, preMatchDiffs[i].second));
      ys.push_back((unsigned long)s.result);
    }

    // dlib requires at least two distinct classes to train.
    unsigned long minLabel = *std::min_element(ys.begin(), ys.end());
    unsigned long maxLabel = *std::max_element(ys.begin(), ys.end());
    if (minLabel == maxLabel)
      throw std::runtime_error("Model::train: training set contains only one class");

    trainer_type trainer;
    trainer.set_c(params.c);
    trainer.set_epsilon(params.epsilon);
    trainer.set_max_iterations(params.maxIterations);
    trainer.set_num_threads(std::max(1UL, params.numThreads));
    if (params.verbose)
      trainer.be_verbose();

    log::debug("Model::train: training on " + std::to_string(xs.size()) + " samples");
    m_df = trainer.train(xs, ys);
    m_trained = true;
    log::info("Model::train: trained (" + std::to_string(m_df.number_of_classes()) + " classes)");
  }

  std::array<double, 4> Model::probabilities(const sample_type &x) const
  {
    std::array<double, 4> probs{};

    const auto &labels = m_df.labels;
    if (labels.empty())
      return probs;

    std::vector<double> scores(labels.size(), 0.0);
    double maxScore = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < labels.size(); ++i)
    {
      scores[i] = dlib::dot(dlib::rowm(m_df.weights, (unsigned long)i), x) - m_df.b((unsigned long)i);
      maxScore = std::max(maxScore, scores[i]);
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < labels.size(); ++i)
    {
      scores[i] = std::exp(scores[i] - maxScore);
      sum += scores[i];
    }
    if (sum <= 0.0)
      sum = 1.0;

    for (std::size_t i = 0; i < labels.size(); ++i)
    {
      const unsigned long label = (unsigned long)labels[i];
      if (label >= 1 && label <= 3)
        probs[label] = scores[i] / sum;
    }
    return probs;
  }

  Prediction Model::predict(const FeatureVector &features) const
  {
    if (!m_trained)
      throw std::runtime_error("Model::predict: model has not been trained or loaded");

    const sample_type x = toSample(features);
    Prediction p;
    p.probs = probabilities(x);
    if (m_temperature != 1.0)
    {
      double total = 0.0;
      for (int k = 1; k <= 3; ++k)
      {
        p.probs[k] = std::pow(std::max(p.probs[k], 1e-12), 1.0 / m_temperature);
        total += p.probs[k];
      }
      for (int k = 1; k <= 3; ++k)
        p.probs[k] /= total;
    }

    uint8_t best = 0;
    double bestVal = -std::numeric_limits<double>::infinity();
    for (uint8_t k = 1; k <= 3; ++k)
    {
      if (p.probs[k] > bestVal)
      {
        bestVal = p.probs[k];
        best = k;
      }
    }
    p.result = best;
    return p;
  }

  void Model::observe(const FeatureVector &features, uint8_t result)
  {
    if (!isOutcome(result))
      throw std::runtime_error("Model::observe: sample has invalid result code");
    const int home = teamKey(features[kHomeTeam]);
    const int away = teamKey(features[kAwayTeam]);
    const double gap = rating(m_teamRatings, home) - rating(m_teamRatings, away);
    const double actual = result == (uint8_t)Outcome::Home ? 1.0 :
                         result == (uint8_t)Outcome::Away ? 0.0 : 0.5;
    const double change = kEloK * (actual - expectedScore(gap));
    m_teamRatings[home] = rating(m_teamRatings, home) + change;
    m_teamRatings[away] = rating(m_teamRatings, away) - change;
    const double homePoints = result == (uint8_t)Outcome::Home ? 3.0 :
                              result == (uint8_t)Outcome::Draw ? 1.0 : 0.0;
    const double awayPoints = result == (uint8_t)Outcome::Away ? 3.0 :
                              result == (uint8_t)Outcome::Draw ? 1.0 : 0.0;
    addFormResult(m_recentPoints, home, homePoints);
    addFormResult(m_recentPoints, away, awayPoints);
  }

  void Model::calibrate(const std::vector<Sample> &samples)
  {
    if (samples.empty())
      throw std::runtime_error("Model::calibrate: need chronological calibration samples");
    std::vector<Prediction> forecasts;
    forecasts.reserve(samples.size());
    for (const auto &s : samples)
    {
      forecasts.push_back(predict(s.features));
      observe(s.features, s.result);
    }
    double bestTemperature = 1.0;
    double bestLoss = std::numeric_limits<double>::infinity();
    // Coarse bounded search is stable for small calibration sets.
    for (int step = 0; step <= 160; ++step)
    {
      const double temperature = 0.2 + (3.0 - 0.2) * step / 160.0;
      double loss = 0.0;
      for (std::size_t i = 0; i < samples.size(); ++i)
      {
        double sum = 0.0;
        std::array<double, 4> scaled{};
        for (int k = 1; k <= 3; ++k)
        {
          scaled[k] = std::pow(std::max(forecasts[i].probs[k], 1e-12), 1.0 / temperature);
          sum += scaled[k];
        }
        loss -= std::log(std::max(scaled[samples[i].result] / sum, 1e-12));
      }
      if (loss < bestLoss)
      {
        bestLoss = loss;
        bestTemperature = temperature;
      }
    }
    m_temperature = bestTemperature;
  }

  void Model::setTemperature(double value)
  {
    if (!(value > 0.0) || !std::isfinite(value))
      throw std::runtime_error("Model::setTemperature: temperature must be positive and finite");
    m_temperature = value;
  }

  void Model::save(const std::string &path) const
  {
    if (!m_trained)
      throw std::runtime_error("Model::save: model has not been trained");

    std::ofstream out(path, std::ios::binary);
    if (!out)
      throw std::runtime_error("Model::save: cannot open '" + path + "' for writing");

    try
    {
      dlib::serialize(out) << kMagic << kVersion << m_mean << m_invStd << m_teamRatings
                           << m_recentPoints << m_temperature << m_df;
    }
    catch (const std::exception &ex)
    {
      throw std::runtime_error(std::string("Model::save: serialization failed: ") + ex.what());
    }
  }

  Model Model::load(const std::string &path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("Model::load: cannot open '" + path + "'");

    Model model;
    uint32_t magic = 0;
    uint32_t version = 0;
    try
    {
      dlib::deserialize(in) >> magic >> version >> model.m_mean >> model.m_invStd
                            >> model.m_teamRatings >> model.m_recentPoints
                            >> model.m_temperature >> model.m_df;
    }
    catch (const std::exception &ex)
    {
      throw std::runtime_error(std::string("Model::load: '") + path + "' is not a valid model: " + ex.what());
    }

    if (magic != kMagic)
      throw std::runtime_error("Model::load: '" + path + "' has a bad magic number");
    if (version != kVersion)
      throw std::runtime_error("Model::load: '" + path + "' has unsupported version " +
                               std::to_string(version) + " (expected " + std::to_string(kVersion) +
                               "); retrain it: older models do not contain Elo, recent-form, and calibration state");
    if (model.m_mean.size() != (long)kModelFeatureCount ||
        model.m_invStd.size() != (long)kModelFeatureCount)
      throw std::runtime_error("Model::load: '" + path + "' has " +
                               std::to_string((long)model.m_mean.size()) +
                               " normaliser dimensions, expected " +
                               std::to_string(kModelFeatureCount));

    model.m_trained = true;
    return model;
  }

  EvalResult evaluate(const Model &model, const std::vector<Sample> &samples)
  {
    EvalResult r;
    r.total = samples.size();
    for (const auto &s : samples)
    {
      const Prediction p = model.predict(s.features);
      if (p.result == s.result)
        ++r.correct;
      if (s.result >= 1 && s.result <= 3 && p.result >= 1 && p.result <= 3)
        r.confusion[s.result][p.result]++;
    }
    return r;
  }

  ForecastMetrics evaluateForecasts(Model model, const std::vector<Sample> &samples,
                                    bool fractionalOdds)
  {
    ForecastMetrics metrics;
    metrics.total = samples.size();
    for (const auto &sample : samples)
    {
      const Prediction forecast = model.predict(sample.features);
      std::array<double, 4> market{};
      double marketSum = 0.0;
      for (int k = 1; k <= 3; ++k)
      {
        const std::size_t index = k == 1 ? kHomeOdds : k == 2 ? kDrawOdds : kAwayOdds;
        const double stored = sample.features[index];
        const double decimal = fractionalOdds ? stored + 1.0 : stored;
        if (!(decimal > 1.0) || !std::isfinite(decimal))
          throw std::runtime_error("evaluateForecasts: odds must convert to decimal odds above 1");
        market[k] = 1.0 / decimal;
        marketSum += market[k];
      }
      for (int k = 1; k <= 3; ++k)
        market[k] /= marketSum;

      uint8_t marketPick = 1;
      for (uint8_t k = 1; k <= 3; ++k)
      {
        if (market[k] > market[marketPick])
          marketPick = k;
        const double actual = sample.result == k ? 1.0 : 0.0;
        metrics.modelBrier += (forecast.probs[k] - actual) * (forecast.probs[k] - actual);
        metrics.marketBrier += (market[k] - actual) * (market[k] - actual);
      }
      if (forecast.result == sample.result)
        ++metrics.modelCorrect;
      if (marketPick == sample.result)
        ++metrics.marketCorrect;
      metrics.modelLogLoss -= std::log(std::max(forecast.probs[sample.result], 1e-12));
      metrics.marketLogLoss -= std::log(std::max(market[sample.result], 1e-12));
      model.observe(sample.features, sample.result);
    }
    if (metrics.total)
    {
      const double n = (double)metrics.total;
      metrics.modelLogLoss /= n;
      metrics.marketLogLoss /= n;
      metrics.modelBrier /= n;
      metrics.marketBrier /= n;
    }
    return metrics;
  }
} // namespace octopus
