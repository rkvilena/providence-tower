import { check } from 'k6';
import http from 'k6/http';
import { SharedArray } from 'k6/data';
import { Counter } from 'k6/metrics';

const fixtureRecords = new SharedArray('fixture records', function () {
  const data = JSON.parse(open('../fixtures/fixture_set.json'));
  return data.records;
});

const statusCodes = new Counter('status_codes');
const codeCounters = {
  '200': new Counter('status_200'),
  '400': new Counter('status_400'),
  '404': new Counter('status_404'),
  '422': new Counter('status_422'),
  '429': new Counter('status_429'),
  '500': new Counter('status_500'),
  other: new Counter('status_other'),
};

const BASE_URL = __ENV.SIM_BASE_URL || 'http://127.0.0.1:18080';
const RESULTS_DIR = (__ENV.SIM_RESULTS_DIR || 'data/simulation_results/latest').replace(
  /\/+$/,
  '',
);

export const options = {
  scenarios: {
    baseline: {
      executor: 'constant-vus',
      vus: Number(__ENV.SIM_VUS || 2),
      duration: __ENV.SIM_DURATION || '10s',
      gracefulStop: '10s',
    },
  },
  thresholds: {
    http_req_failed: ['rate==0'],
    checks: ['rate==1'],
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'max'],
};

function metricValues(data, name) {
  const entry = (data.metrics || {})[name];
  if (!entry) {
    return {};
  }
  return entry.values || entry;
}

function buildReport(data) {
  const requests = metricValues(data, 'http_reqs');
  const iterations = metricValues(data, 'iterations');
  const failed = metricValues(data, 'http_req_failed');
  const checks = metricValues(data, 'checks');
  const duration = metricValues(data, 'http_req_duration');

  const statusBreakdown = [];
  for (const [code, metricName] of Object.entries({
    '200': 'status_200',
    '400': 'status_400',
    '404': 'status_404',
    '422': 'status_422',
    '429': 'status_429',
    '500': 'status_500',
    other: 'status_other',
  })) {
    const count = Number(metricValues(data, metricName).count || 0);
    if (count > 0) {
      statusBreakdown.push(`${code}: ${count}`);
    }
  }

  const fmt = (value, digits = 2) =>
    Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : 'n/a';

  const lines = [
    '# RAG Simulation Baseline Report',
    '',
    '## Requests',
    '',
    `- Requests: ${Math.round(Number(requests.count || 0))}`,
    `- Iterations: ${Math.round(Number(iterations.count || 0))}`,
    `- RPS: ${fmt(requests.rate)}`,
    '',
    '## Status',
    '',
    `- http_req_failed rate: ${fmt(failed.rate, 4)}`,
    `- checks pass rate: ${fmt(checks.rate, 4)}`,
    `- Status codes: ${statusBreakdown.length > 0 ? statusBreakdown.join(', ') : 'none'}`,
    '',
    '## Latency',
    '',
    `- Avg: ${fmt(duration.avg)} ms`,
    `- p90: ${fmt(duration['p(90)'])} ms`,
    `- p95: ${fmt(duration['p(95)'])} ms`,
    `- Max: ${fmt(duration.max)} ms`,
    '',
  ];
  return lines.join('\n');
}

export default function () {
  const record = fixtureRecords[__ITER % fixtureRecords.length];
  const payload = JSON.stringify({ query: record.user_query });
  const response = http.post(`${BASE_URL}/rag/chat`, payload, {
    headers: { 'Content-Type': 'application/json' },
    tags: { name: 'rag_chat' },
  });

  const statusKey = String(response.status);
  statusCodes.add(1, { status: statusKey });
  const counter = codeCounters[statusKey] || codeCounters.other;
  counter.add(1);

  let body = {};
  try {
    body = response.json();
  } catch (error) {
    body = {};
  }
  const answer =
    body && body.final_answer !== undefined ? body.final_answer : body.response;

  check(response, {
    'status is 200': (res) => res.status === 200,
    'answer is non-empty': () =>
      typeof answer === 'string' && answer.trim().length > 0,
  });
}

export function handleSummary(data) {
  return {
    [`${RESULTS_DIR}/summary.json`]: JSON.stringify(data, null, 2),
    [`${RESULTS_DIR}/report.md`]: buildReport(data),
  };
}
