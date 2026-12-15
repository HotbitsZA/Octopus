/* OctopusUI - the front end.
 *
 * A small, dependency free single page application that talks to the JSON API
 * of the Drogon server. Every change is written straight to the csv files in
 * the data directory.
 */
'use strict';

const state = {
  leagues: [],
  league: null,
  teams: [],
  fixtures: [],
  predictions: [],
  bestPicks: [],
  report: null,
  trainingTotal: 0,
  trainingOffset: null, // null -> show the newest rows
  trainingLimit: 25,
};

const $ = (id) => document.getElementById(id);

/* ------------------------------------------------------------------ utils */

function toast(message, kind) {
  const element = $('toast');
  element.textContent = message;
  element.className = 'toast ' + (kind || '');
  element.classList.remove('hidden');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.add('hidden'), 4200);
}

async function api(path, options) {
  const response = await fetch(path, Object.assign({
    headers: { 'Content-Type': 'application/json' },
  }, options || {}));

  let payload = null;
  const text = await response.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch (error) {
      payload = null;
    }
  }

  if (!response.ok) {
    const message = payload && payload.error ? payload.error : ('request failed: ' + response.status);
    throw new Error(message);
  }
  return payload;
}

function number(value, digits) {
  if (value === null || value === undefined || value === '') return '-';
  const parsed = Number(value);
  if (!isFinite(parsed)) return '-';
  return digits === undefined ? String(parsed) : parsed.toFixed(digits);
}

function outcomeLabel(result) {
  return result === 1 ? 'home win' : (result === 2 ? 'draw' : 'away win');
}

function outcomeClass(result) {
  return result === 1 ? 'home' : (result === 2 ? 'draw' : 'away');
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function cell(row, text, className) {
  const td = document.createElement('td');
  td.textContent = text;
  if (className) td.className = className;
  row.appendChild(td);
  return td;
}

/* ---------------------------------------------------------------- leagues */

async function loadLeagues() {
  try {
    const payload = await api('/api/leagues');
    state.leagues = payload.leagues || [];
    $('data-dir').textContent = 'data: ' + payload.dataDir;
    renderLeagues();

    if (state.league && !state.leagues.some((league) => league.name === state.league)) {
      state.league = null;
    }
    if (!state.league && state.leagues.length) {
      await selectLeague(state.leagues[0].name);
    } else if (state.league) {
      await refreshLeague();
    } else {
      $('league-panel').classList.add('hidden');
      $('no-league').classList.remove('hidden');
    }
  } catch (error) {
    toast(error.message, 'error');
  }
}

function renderLeagues() {
  const list = $('league-list');
  clear(list);
  $('league-empty').classList.toggle('hidden', state.leagues.length > 0);

  state.leagues.forEach((league) => {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = league.name === state.league ? 'active' : '';
    button.innerHTML = '<span></span><span class="count"></span>';
    button.children[0].textContent = league.name;
    button.children[1].textContent = league.pending + ' pending';
    button.addEventListener('click', () => selectLeague(league.name));
    item.appendChild(button);
    list.appendChild(item);
  });
}

async function selectLeague(name) {
  state.league = name;
  state.trainingOffset = null;
  state.predictions = [];
  state.bestPicks = [];
  state.report = null;
  renderPredictions();
  renderReport();
  renderLeagues();
  await refreshLeague();
}

function currentLeague() {
  return state.leagues.find((league) => league.name === state.league) || null;
}

async function refreshLeague() {
  if (!state.league) return;
  const league = currentLeague();
  if (!league) {
    await loadLeagues();
    return;
  }

  $('no-league').classList.add('hidden');
  $('league-panel').classList.remove('hidden');
  $('league-title').textContent = league.name;
  $('league-files').textContent = league.predictPath;
  $('fixture-teams-file').textContent = league.teamsPath;
  $('fixture-predict-file').textContent = league.predictPath;
  $('fixtures-odds-file').textContent = league.predictPath;
  $('predict-model').textContent = league.modelPath;
  $('predict-output').textContent = league.predictionsPath;
  $('train-model-file').textContent = league.modelPath;
  $('train-data-file').textContent = league.trainPath;
  $('manual-train-file').textContent = league.trainPath;
  $('report-csv-file').textContent = league.reportCsvPath || '<League>_report.csv';
  $('report-json-file').textContent = league.reportJsonPath || '<League>_report.json';

  renderStats(league);

  await Promise.all([loadTeams(), loadFixtures(), loadTraining()]);
}

function renderStats(league) {
  const stats = $('league-stats');
  clear(stats);
  const entries = [
    { label: 'teams', value: league.teamCount },
    { label: 'finished', value: league.trainRows },
    { label: 'pending', value: league.pending },
    { label: 'model', value: league.hasModel ? 'ready' : 'none' },
  ];
  entries.forEach((entry) => {
    const box = document.createElement('div');
    box.className = 'stat';
    const value = document.createElement('div');
    value.className = 'value';
    value.textContent = entry.value;
    const label = document.createElement('div');
    label.className = 'label';
    label.textContent = entry.label;
    box.appendChild(value);
    box.appendChild(label);
    stats.appendChild(box);
  });
}

/* ------------------------------------------------------------------ teams */

async function loadTeams() {
  try {
    const payload = await api('/api/leagues/' + encodeURIComponent(state.league) + '/teams');
    state.teams = payload.teams || [];
    fillTeamSelect('home-team');
    fillTeamSelect('away-team');
    fillTeamSelect('manual-home-team');
    fillTeamSelect('manual-away-team');
  } catch (error) {
    toast(error.message, 'error');
  }
}

function fillTeamSelect(id) {
  const select = $(id);
  const previous = select.value;
  clear(select);
  state.teams.forEach((team) => {
    const option = document.createElement('option');
    option.value = team.id;
    option.textContent = team.display + ' (#' + team.id + ')';
    select.appendChild(option);
  });
  if (previous) select.value = previous;
}

/* --------------------------------------------------------------- fixtures */

async function loadFixtures() {
  try {
    const payload = await api('/api/leagues/' + encodeURIComponent(state.league) + '/fixtures');
    state.fixtures = payload.fixtures || [];
    renderFixtures();
  } catch (error) {
    toast(error.message, 'error');
  }
}

function oddsInput(row, value, key, index) {
  const td = document.createElement('td');
  const input = document.createElement('input');
  input.type = 'number';
  input.min = '0.01';
  input.step = '0.01';
  input.required = true;
  input.className = 'odds-input';
  // JSON numbers such as 2.1499999999999999 should show up as 2.15.
  input.value = Number(value).toFixed(6).replace(/0+$/, '').replace(/\.$/, '');
  input.dataset.odds = key;
  input.title = 'edit ' + key + ' and save the new odds';
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      saveFixtureOdds(index, row);
    }
  });
  td.appendChild(input);
  row.appendChild(td);
}

function renderFixtures() {
  const body = $('fixtures-table').querySelector('tbody');
  clear(body);
  $('pending-count').textContent = state.fixtures.length;
  $('fixtures-empty').classList.toggle('hidden', state.fixtures.length > 0);

  state.fixtures.forEach((fixture) => {
    const row = document.createElement('tr');
    cell(row, fixture.index + 1, 'num');
    cell(row, fixture.home);
    cell(row, number(fixture.homePos), 'num');
    oddsInput(row, fixture.homeOdds, 'homeOdds', fixture.index);
    oddsInput(row, fixture.drawOdds, 'drawOdds', fixture.index);
    oddsInput(row, fixture.awayOdds, 'awayOdds', fixture.index);
    cell(row, number(fixture.awayPos), 'num');
    cell(row, fixture.away);

    const resultCell = document.createElement('td');
    const group = document.createElement('div');
    group.className = 'result-buttons';
    [1, 2, 3].forEach((result) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = result;
      button.title = 'record the result: ' + outcomeLabel(result);
      button.addEventListener('click', () => recordResult(fixture.index, result));
      group.appendChild(button);
    });
    resultCell.appendChild(group);
    row.appendChild(resultCell);

    const actions = document.createElement('td');
    actions.className = 'fixture-actions';
    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'ghost save-odds';
    save.textContent = 'Save odds';
    save.title = 'write the edited odds to the pending file';
    save.addEventListener('click', () => saveFixtureOdds(fixture.index, row));
    actions.appendChild(save);

    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'icon-button';
    remove.textContent = '✕';
    remove.title = 'remove this fixture';
    remove.addEventListener('click', () => removeFixture(fixture.index));
    actions.appendChild(remove);
    row.appendChild(actions);

    body.appendChild(row);
  });
}

async function addFixture(event) {
  event.preventDefault();
  const payload = {
    homeId: Number($('home-team').value),
    homePos: Number($('home-pos').value),
    homeOdds: Number($('home-odds').value),
    drawOdds: Number($('draw-odds').value),
    awayOdds: Number($('away-odds').value),
    awayPos: Number($('away-pos').value),
    awayId: Number($('away-team').value),
  };
  try {
    const result = await api('/api/leagues/' + encodeURIComponent(state.league) + '/fixtures', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    toast('Fixture added to ' + result.path, 'success');
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function saveFixtureOdds(index, row) {
  const payload = {};
  let valid = true;
  row.querySelectorAll('.odds-input').forEach((input) => {
    const value = Number(input.value);
    if (!input.value.trim() || !isFinite(value) || value <= 0) valid = false;
    payload[input.dataset.odds] = value;
  });
  if (!valid) {
    toast('Odds have to be numbers greater than 0', 'error');
    return;
  }

  try {
    await api('/api/leagues/' + encodeURIComponent(state.league) + '/fixtures/' + index, {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
    toast('Odds updated', 'success');
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function removeFixture(index) {
  try {
    await api('/api/leagues/' + encodeURIComponent(state.league) + '/fixtures/' + index, {
      method: 'DELETE',
    });
    toast('Fixture removed', 'success');
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function recordResult(index, result) {
  try {
    await api('/api/leagues/' + encodeURIComponent(state.league) + '/results', {
      method: 'POST',
      body: JSON.stringify({ index: index, result: result }),
    });
    toast('Result recorded, the match is now training data', 'success');
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  }
}

/* -------------------------------------------------------------- training */

async function loadTraining() {
  try {
    const limit = state.trainingLimit;
    let offset = state.trainingOffset;
    const query = '/api/leagues/' + encodeURIComponent(state.league) + '/training?limit=' + limit +
      (offset === null ? '' : '&offset=' + offset);
    const payload = await api(query);
    state.trainingTotal = payload.total || 0;
    if (offset === null) {
      offset = Math.max(0, state.trainingTotal - limit);
      state.trainingOffset = offset;
    } else if (offset > 0 && offset >= state.trainingTotal) {
      offset = Math.max(0, state.trainingTotal - limit);
      state.trainingOffset = offset;
      return loadTraining();
    }
    renderTraining(payload.rows || []);
  } catch (error) {
    toast(error.message, 'error');
  }
}

function renderTraining(rows) {
  const body = $('training-table').querySelector('tbody');
  clear(body);
  $('training-count').textContent = state.trainingTotal;

  rows.forEach((row) => {
    const tr = document.createElement('tr');
    cell(tr, row.index + 1, 'num');
    cell(tr, row.home);
    cell(tr, number(row.homePos), 'num');
    cell(tr, number(row.homeOdds), 'num');
    cell(tr, number(row.drawOdds), 'num');
    cell(tr, number(row.awayOdds), 'num');
    cell(tr, number(row.awayPos), 'num');
    cell(tr, row.away);

    const resultCell = document.createElement('td');
    const badge = document.createElement('span');
    badge.className = 'result ' + outcomeClass(row.result);
    badge.textContent = row.result;
    badge.title = outcomeLabel(row.result);
    resultCell.appendChild(badge);
    tr.appendChild(resultCell);

    body.appendChild(tr);
  });
}

async function addManualResult(event) {
  event.preventDefault();
  const payload = {
    homeId: Number($('manual-home-team').value),
    homePos: Number($('manual-home-pos').value),
    homeOdds: Number($('manual-home-odds').value),
    drawOdds: Number($('manual-draw-odds').value),
    awayOdds: Number($('manual-away-odds').value),
    awayPos: Number($('manual-away-pos').value),
    awayId: Number($('manual-away-team').value),
    result: Number($('manual-result').value),
  };
  try {
    await api('/api/leagues/' + encodeURIComponent(state.league) + '/results/manual', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    toast('The match was added to the training data', 'success');
    state.trainingOffset = null;
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function trainModel() {
  const button = $('train-model');
  button.disabled = true;
  button.textContent = 'Training…';
  try {
    const payload = await api('/api/leagues/' + encodeURIComponent(state.league) + '/train', {
      method: 'POST',
      body: '{}',
    });
    $('train-summary').textContent = payload.validationSamples
      ? 'Trained on ' + payload.samples + ' matches. Chronological holdout (' + payload.validationSamples +
        '): accuracy ' + number(payload.accuracy * 100, 1) + '% vs market ' +
        number(payload.marketAccuracy * 100, 1) + '%, log loss ' +
        number(payload.modelLogLoss, 3) + ' vs previous model ' + number(payload.baselineLogLoss, 3) +
        ' / market ' + number(payload.marketLogLoss, 3) +
        ', Brier ' + number(payload.modelBrier, 3) + ' vs market ' + number(payload.marketBrier, 3) +
        ', draw recall ' + number(payload.drawRecall * 100, 1) + '% vs previous model ' +
        number(payload.baselineDrawRecall * 100, 1) + '%, temperature ' +
        number(payload.temperature, 2) + '. (' + payload.model + ')'
      : 'Trained on ' + payload.samples + ' matches. Need more history for a chronological calibration report. (' +
        payload.model + ')';
    toast('Model trained on ' + payload.samples + ' matches', 'success');
    await afterChange();
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    button.disabled = false;
    button.textContent = 'Train model';
  }
}

/* ----------------------------------------------------------- predictions */

async function runPrediction() {
  const button = $('run-prediction');
  button.disabled = true;
  button.textContent = 'Predicting…';
  try {
    const payload = await api('/api/leagues/' + encodeURIComponent(state.league) + '/predict', {
      method: 'POST',
      body: JSON.stringify({ hedge: Number($('hedge-margin').value) }),
    });
    state.predictions = payload.predictions || [];
    state.bestPicks = payload.bestPicks || [];
    renderPredictions();
    toast('Predictions written to ' + payload.path, 'success');
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    button.disabled = false;
    button.textContent = 'Run prediction';
  }
}

function selectionLabel(pick) {
  if (pick.outcome === 2) return 'Draw';
  return (pick.outcome === 1 ? pick.home : pick.away) + ' win';
}

function pickMetric(label, value, className) {
  const metric = document.createElement('span');
  metric.className = 'pick-metric' + (className ? ' ' + className : '');
  const caption = document.createElement('span');
  caption.className = 'pick-metric-label';
  caption.textContent = label;
  const amount = document.createElement('strong');
  amount.textContent = value;
  metric.appendChild(caption);
  metric.appendChild(amount);
  return metric;
}

function renderBestPicks() {
  const list = $('best-picks');
  clear(list);

  const picks = state.bestPicks || [];
  const empty = $('best-picks-empty');
  empty.textContent = state.predictions.length
    ? 'No outcome has positive estimated value at the listed odds.'
    : 'Run a prediction to rank the picks.';
  empty.classList.toggle('hidden', picks.length > 0);

  picks.forEach((pick, i) => {
    const card = document.createElement('div');
    card.className = 'pick';

    const rank = document.createElement('div');
    rank.className = 'pick-rank';
    rank.textContent = String(i + 1);
    card.appendChild(rank);

    const body = document.createElement('div');
    body.className = 'pick-body';

    const match = document.createElement('div');
    match.className = 'pick-match';
    match.textContent = pick.home + ' vs ' + pick.away;
    body.appendChild(match);

    const selection = document.createElement('div');
    selection.className = 'pick-selection ' + outcomeClass(pick.outcome);
    selection.textContent = selectionLabel(pick);
    body.appendChild(selection);

    const metrics = document.createElement('div');
    metrics.className = 'pick-metrics';
    metrics.appendChild(pickMetric('probability', number(pick.probability * 100, 1) + '%'));
    metrics.appendChild(pickMetric('odds', number(pick.odds, 2)));
    const decimal = Number(pick.decimalOdds);
    if (isFinite(decimal) && Math.abs(decimal - Number(pick.odds)) > 1e-9) {
      metrics.appendChild(pickMetric('decimal', number(decimal, 2)));
    }
    const value = Number(pick.expectedValue) * 100;
    metrics.appendChild(pickMetric('est. value', (value >= 0 ? '+' : '') + number(value, 1) + '%',
                                   value >= 0 ? 'positive' : 'negative'));
    body.appendChild(metrics);

    card.appendChild(body);
    list.appendChild(card);
  });
}

function renderPredictions() {
  renderBestPicks();

  const body = $('predictions-table').querySelector('tbody');
  clear(body);
  $('predictions-empty').classList.toggle('hidden', state.predictions.length > 0);

  state.predictions.forEach((prediction) => {
    const row = document.createElement('tr');
    cell(row, prediction.index + 1, 'num');
    cell(row, prediction.home);
    cell(row, prediction.away);

    const pick = document.createElement('td');
    const badge = document.createElement('span');
    badge.className = 'result ' + outcomeClass(prediction.result);
    badge.textContent = prediction.result;
    badge.title = outcomeLabel(prediction.result);
    pick.appendChild(badge);
    row.appendChild(pick);

    [prediction.probHome, prediction.probDraw, prediction.probAway].forEach((probability) => {
      const td = document.createElement('td');
      td.className = 'num';
      const bar = document.createElement('span');
      bar.className = 'bar';
      const fill = document.createElement('span');
      fill.style.width = Math.round(probability * 100) + '%';
      bar.appendChild(fill);
      td.appendChild(bar);
      td.appendChild(document.createTextNode(number(probability * 100, 1) + '%'));
      row.appendChild(td);
    });

    cell(row, prediction.hedge || '-');
    body.appendChild(row);
  });
}

/* ---------------------------------------------------------------- reports */

function outcomeBadge(result) {
  const badge = document.createElement('span');
  badge.className = 'result ' + outcomeClass(result);
  badge.textContent = result === 1 ? '1' : (result === 2 ? '2' : '3');
  badge.title = outcomeLabel(result);
  return badge;
}

function outcomeShort(result) {
  return result === 1 ? 'Home' : (result === 2 ? 'Draw' : 'Away');
}

function renderReportStats(report) {
  const stats = $('report-stats');
  clear(stats);
  const actual = report.actual_vs_market || {};
  const entries = [
    { label: 'backtest matches', value: actual.samples === undefined ? '-' : actual.samples },
    { label: 'model correct', value: number(100 * (actual.model_accuracy || 0), 1) + '%' },
    { label: 'market correct', value: number(100 * (actual.market_accuracy || 0), 1) + '%' },
    { label: 'value picks', value: (report.value_picks || []).length },
    { label: 'upsets', value: (report.upsets || []).length },
  ];
  entries.forEach((entry) => {
    const box = document.createElement('div');
    box.className = 'stat';
    const value = document.createElement('div');
    value.className = 'value';
    value.textContent = entry.value;
    const label = document.createElement('div');
    label.className = 'label';
    label.textContent = entry.label;
    box.appendChild(value);
    box.appendChild(label);
    stats.appendChild(box);
  });
}

function renderReportTable(id, rows, buildRow) {
  const body = $(id).querySelector('tbody');
  clear(body);
  (rows || []).forEach((row) => body.appendChild(buildRow(row)));
}

function renderReport() {
  const report = state.report;
  const empty = $('report-empty');
  const hasRows = !!(report && (report.value_picks || report.upsets || report.team_accuracy));
  empty.classList.toggle('hidden', hasRows);
  if (!report) {
    $('report-stats').textContent = '';
    renderReportTable('report-picks-table', [], () => document.createElement('tr'));
    renderReportTable('report-upsets-table', [], () => document.createElement('tr'));
    renderReportTable('report-teams-table', [], () => document.createElement('tr'));
    return;
  }

  renderReportStats(report);

  renderReportTable('report-picks-table', report.value_picks, (pick) => {
    const row = document.createElement('tr');
    cell(row, pick.rank, 'num');
    cell(row, pick.home);
    cell(row, pick.away);
    const outcome = document.createElement('td');
    outcome.appendChild(outcomeBadge(pick.outcome));
    row.appendChild(outcome);
    cell(row, number(100 * pick.probability, 1) + '%', 'num');
    cell(row, number(pick.decimal_odds, 2), 'num');
    cell(row, (pick.expected_value >= 0 ? '+' : '') + number(100 * pick.expected_value, 1) + '%',
         pick.expected_value >= 0 ? 'positive' : 'negative');
    return row;
  });

  renderReportTable('report-upsets-table', report.upsets, (upset) => {
    const row = document.createElement('tr');
    cell(row, upset.rank, 'num');
    cell(row, upset.home);
    cell(row, upset.away);
    cell(row, outcomeShort(upset.market_favourite));
    const model = document.createElement('td');
    model.appendChild(outcomeBadge(upset.model_pick));
    row.appendChild(model);
    cell(row, number(100 * upset.model_probability, 1) + '%', 'num');
    cell(row, number(100 * upset.probability_gap, 1) + ' pts', 'num');
    return row;
  });

  renderReportTable('report-teams-table', report.team_accuracy, (team) => {
    const row = document.createElement('tr');
    cell(row, team.rank, 'num');
    cell(row, team.team);
    cell(row, team.matches, 'num');
    cell(row, team.correct, 'num');
    cell(row, number(100 * team.accuracy, 1) + '%', 'num');
    return row;
  });
}

async function generateReport() {
  const button = $('generate-report');
  button.disabled = true;
  button.textContent = 'Generating…';
  try {
    const payload = await api('/api/leagues/' + encodeURIComponent(state.league) + '/report', {
      method: 'POST',
      body: JSON.stringify({}),
    });
    state.report = payload;
    renderReport();
    toast('Report written to ' + (payload.paths ? payload.paths.csv : 'CSV/JSON files'), 'success');
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    button.disabled = false;
    button.textContent = 'Generate report';
  }
}

/* ------------------------------------------------------------------ misc */

async function afterChange() {
  const leagues = await api('/api/leagues');
  state.leagues = leagues.leagues || [];
  renderLeagues();
  await refreshLeague();
}

function setupTabs() {
  document.querySelectorAll('.tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach((other) => other.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach((panel) => panel.classList.remove('active'));
      tab.classList.add('active');
      $('tab-' + tab.dataset.tab).classList.add('active');
    });
  });
}

function setup() {
  setupTabs();
  $('reload-leagues').addEventListener('click', loadLeagues);
  $('fixture-form').addEventListener('submit', addFixture);
  $('manual-form').addEventListener('submit', addManualResult);
  $('train-model').addEventListener('click', trainModel);
  $('run-prediction').addEventListener('click', runPrediction);
  $('generate-report').addEventListener('click', generateReport);
  $('training-prev').addEventListener('click', () => {
    state.trainingOffset = Math.max(0, (state.trainingOffset || 0) - state.trainingLimit);
    loadTraining();
  });
  $('training-next').addEventListener('click', () => {
    state.trainingOffset = (state.trainingOffset || 0) + state.trainingLimit;
    loadTraining();
  });
  loadLeagues();
}

document.addEventListener('DOMContentLoaded', setup);
