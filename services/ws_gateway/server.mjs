import http from 'node:http';

/**
 * Server-side filtered WebSocket & REST gateway skeleton.
 * Evaluates per-client filter predicates before broadcasting to prevent sending
 * the full OPRA firehose to browser clients.
 */

const PORT = Number(process.env.PORT || 8080);

export function matchesClientFilter(flow, filter = {}) {
  if (filter.tickers?.length && !filter.tickers.includes(flow.ticker)) return false;
  if (filter.cp && filter.cp !== 'ALL' && flow.cp !== filter.cp) return false;
  if (filter.side && filter.side !== 'ALL' && flow.side !== filter.side) return false;
  if (filter.tradeType && filter.tradeType !== 'ALL' && flow.trade_type !== filter.tradeType) return false;
  if (filter.minPrem && flow.premium < filter.minPrem) return false;
  if (filter.minVolOi && flow.vol_oi_ratio < filter.minVolOi) return false;
  if (filter.minDte !== undefined && flow.dte < filter.minDte) return false;
  if (filter.maxDte !== undefined && flow.dte > filter.maxDte) return false;
  return true;
}

const recentTape = [];

const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok', bufferedPrints: recentTape.length }));
    return;
  }

  if (req.url?.startsWith('/api/v1/flow/recent')) {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ items: recentTape.slice(0, 200) }));
    return;
  }

  res.writeHead(404, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify({ error: 'Not found' }));
});

if (import.meta.url === `file://${process.argv[1]}`) {
  server.listen(PORT, () => {
    console.log(`WS/REST gateway listening on :${PORT}`);
  });
}
