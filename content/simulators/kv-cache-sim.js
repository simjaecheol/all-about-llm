import { escapeHtml } from '../../app/ui/shell.js';

const REQ_COLORS = ['#38bdf8', '#818cf8', '#34d399', '#fbbf24', '#fb7185'];

export function createKvCacheSim(mountEl) {
  const TOTAL_SLOTS = 24;
  const MAX_LEN = 8; // Traditional reserves 8 contiguous slots per request
  let requests = [
    { id: 'Req A', tokens: 3, color: REQ_COLORS[0] },
    { id: 'Req B', tokens: 5, color: REQ_COLORS[1] },
  ];
  let nextChar = 67; // 'C'

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 05 · KV CACHE &amp; PAGEDATTENTION</div>
          <h2>연속 메모리 할당 vs PagedAttention 블록 비교</h2>
          <p>요청을 추가하고 토큰을 생성해 보며 기존 방식의 메모리 단편화(낭비)와 PagedAttention의 동적 페이징 효율을 비교하세요.</p>
        </div>
        <div class="sim-btn-group">
          <button class="sim-btn active" id="kv-add">+ 요청 추가</button>
          <button class="sim-btn" id="kv-step">▶ 토큰 +1 생성</button>
          <button class="sim-btn" id="kv-reset">↺ 초기화</button>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        <div style="background:var(--surface-elevated);border:1px solid var(--border);border-radius:12px;padding:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <b style="font-size:13.5px;color:var(--rose);">기존 방식 (연속 사전 예약)</b>
            <span id="kv-trad-stat" style="font-family:var(--font-mono);font-size:11.5px;color:var(--rose);"></span>
          </div>
          <div id="kv-trad-grid" style="display:grid;grid-template-columns:repeat(8,1fr);gap:5px;"></div>
          <p style="font-size:11.5px;color:var(--muted);margin-top:10px;">요청당 최대 길이(8블록)를 미리 예약 → 미사용 영역(점선)이 그대로 낭비되어 최대 3개 요청만 수용 가능</p>
        </div>

        <div style="background:var(--surface-elevated);border:1px solid var(--border);border-radius:12px;padding:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <b style="font-size:13.5px;color:var(--emerald);">PagedAttention (동적 비연속 블록)</b>
            <span id="kv-paged-stat" style="font-family:var(--font-mono);font-size:11.5px;color:var(--emerald);"></span>
          </div>
          <div id="kv-paged-grid" style="display:grid;grid-template-columns:repeat(8,1fr);gap:5px;"></div>
          <p style="font-size:11.5px;color:var(--muted);margin-top:10px;">실제 필요한 만큼만 물리 블록을 동적 할당 → 단편화 0%, 동일 GPU에서 더 많은 동시 요청 처리</p>
        </div>
      </div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">활성 요청 수</div><div class="m-val" id="kv-reqs">0</div></div>
        <div class="sim-metric"><div class="m-label">실제 사용 블록</div><div class="m-val" id="kv-used">0</div></div>
        <div class="sim-metric"><div class="m-label">기존 방식 메모리 낭비율</div><div class="m-val" style="color:var(--rose)" id="kv-waste">0%</div></div>
        <div class="sim-metric"><div class="m-label">PagedAttention 낭비율</div><div class="m-val" style="color:var(--emerald)">~0%</div></div>
      </div>
    </div>
  `;

  function render() {
    // Traditional: each request gets 8 contiguous blocks (max 3 requests fit in 24)
    const tradCells = Array.from({ length: TOTAL_SLOTS }, () => ({ label: '', bg: 'transparent', border: 'var(--border)', dashed: false }));
    let tradUsed = 0;
    let tradReserved = 0;
    requests.slice(0, 3).forEach((req, rIdx) => {
      const start = rIdx * MAX_LEN;
      tradReserved += MAX_LEN;
      for (let i = 0; i < MAX_LEN; i++) {
        if (i < req.tokens) {
          tradUsed++;
          tradCells[start + i] = { label: req.id.slice(-1), bg: req.color, border: req.color, dashed: false };
        } else {
          tradCells[start + i] = { label: '낭비', bg: 'rgba(251,113,133,0.12)', border: 'var(--rose)', dashed: true };
        }
      }
    });

    // PagedAttention: interleaved physical blocks allocated strictly as needed
    const pagedCells = Array.from({ length: TOTAL_SLOTS }, () => ({ label: '', bg: 'transparent', border: 'var(--border)' }));
    let slot = 0;
    const maxTok = Math.max(0, ...requests.map((r) => r.tokens));
    for (let t = 0; t < maxTok; t++) {
      for (const req of requests) {
        if (t < req.tokens && slot < TOTAL_SLOTS) {
          pagedCells[slot++] = { label: req.id.slice(-1), bg: req.color, border: req.color };
        }
      }
    }

    mountEl.querySelector('#kv-trad-grid').innerHTML = tradCells
      .map((c) => `<div style="height:30px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:700;background:${c.bg};border:1px ${c.dashed ? 'dashed' : 'solid'} ${c.border};color:${c.dashed ? 'var(--rose)' : (c.label ? '#062134' : 'var(--muted)')};">${escapeHtml(c.label)}</div>`)
      .join('');

    mountEl.querySelector('#kv-paged-grid').innerHTML = pagedCells
      .map((c) => `<div style="height:30px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:10.5px;font-weight:700;background:${c.bg};border:1px solid ${c.border};color:${c.label ? '#062134' : 'var(--muted)'};">${escapeHtml(c.label)}</div>`)
      .join('');

    const totalToks = requests.reduce((a, r) => a + r.tokens, 0);
    const wastePct = tradReserved ? (((tradReserved - tradUsed) / tradReserved) * 100).toFixed(0) : 0;
    mountEl.querySelector('#kv-trad-stat').textContent = requests.length > 3 ? `OOM (${requests.length - 3}건 대기)` : `예약 ${tradReserved}/${TOTAL_SLOTS}`;
    mountEl.querySelector('#kv-paged-stat').textContent = `사용 ${Math.min(totalToks, TOTAL_SLOTS)}/${TOTAL_SLOTS}`;
    mountEl.querySelector('#kv-reqs').textContent = `${requests.length}건`;
    mountEl.querySelector('#kv-used').textContent = `${totalToks} / ${TOTAL_SLOTS}`;
    mountEl.querySelector('#kv-waste').textContent = `${wastePct}%`;
  }

  mountEl.querySelector('#kv-add').addEventListener('click', () => {
    const totalToks = requests.reduce((a, r) => a + r.tokens, 0);
    if (requests.length >= 5 || totalToks >= TOTAL_SLOTS - 1) return;
    requests.push({ id: `Req ${String.fromCharCode(nextChar++)}`, tokens: 2, color: REQ_COLORS[requests.length % REQ_COLORS.length] });
    render();
  });

  mountEl.querySelector('#kv-step').addEventListener('click', () => {
    let total = requests.reduce((a, r) => a + r.tokens, 0);
    requests.forEach((r) => {
      if (r.tokens < MAX_LEN && total < TOTAL_SLOTS) {
        r.tokens += 1;
        total += 1;
      }
    });
    render();
  });

  mountEl.querySelector('#kv-reset').addEventListener('click', () => {
    requests = [
      { id: 'Req A', tokens: 3, color: REQ_COLORS[0] },
      { id: 'Req B', tokens: 5, color: REQ_COLORS[1] },
    ];
    nextChar = 67;
    render();
  });

  render();
  return { unmount() {} };
}
