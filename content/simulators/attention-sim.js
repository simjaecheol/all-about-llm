import { escapeHtml } from '../../app/ui/shell.js';

const SCENARIOS = [
  {
    name: '지시 대명사 해소 (Coreference)',
    tokens: ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'tired'],
    defaultIdx: 7,
    heads: {
      'Head 1 (의미·지시 대상)': {
        7: [0.04, 0.56, 0.03, 0.05, 0.02, 0.08, 0.05, 0.05, 0.04, 0.08],
        3: [0.05, 0.28, 0.14, 0.12, 0.04, 0.25, 0.03, 0.03, 0.02, 0.04],
        9: [0.02, 0.34, 0.02, 0.03, 0.02, 0.04, 0.08, 0.31, 0.06, 0.08],
      },
      'Head 2 (문법·근접 문맥)': {
        7: [0.02, 0.12, 0.03, 0.04, 0.04, 0.14, 0.26, 0.12, 0.17, 0.06],
        3: [0.06, 0.14, 0.31, 0.15, 0.09, 0.16, 0.03, 0.02, 0.02, 0.02],
        9: [0.02, 0.08, 0.02, 0.03, 0.02, 0.05, 0.10, 0.19, 0.37, 0.12],
      },
    },
  },
  {
    name: '한국어 문맥 집중',
    tokens: ['트랜스포머', '모델은', '긴', '문장의', '핵심', '단어에', '가중치를', '집중한다'],
    defaultIdx: 7,
    heads: {
      'Head 1 (주어-서술어)': {
        7: [0.22, 0.29, 0.03, 0.05, 0.08, 0.10, 0.16, 0.07],
        6: [0.06, 0.08, 0.04, 0.08, 0.18, 0.28, 0.11, 0.17],
      },
      'Head 2 (목적어-수식어)': {
        7: [0.05, 0.07, 0.05, 0.09, 0.16, 0.22, 0.29, 0.07],
        6: [0.04, 0.05, 0.12, 0.19, 0.24, 0.19, 0.10, 0.07],
      },
    },
  },
];

function getWeights(scenario, headName, queryIdx) {
  const table = scenario.heads[headName] || {};
  if (table[queryIdx]) return table[queryIdx];
  // Smooth distance + slight semantic focus fallback for any clicked token
  const n = scenario.tokens.length;
  const raw = Array.from({ length: n }, (_, j) => {
    const dist = Math.abs(queryIdx - j);
    return Math.exp(-dist * 0.55) + (j === 1 || j === 0 ? 0.15 : 0);
  });
  const s = raw.reduce((a, b) => a + b, 0);
  return raw.map((v) => v / s);
}

export function createAttentionSim(mountEl) {
  let scIdx = 0;
  let headNames = Object.keys(SCENARIOS[0].heads);
  let activeHead = headNames[0];
  let qIdx = SCENARIOS[0].defaultIdx;

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 03 · MULTI-HEAD SELF-ATTENTION</div>
          <h2>Self-Attention 가중치(Q·Kᵀ / √dₖ) 탐색기</h2>
          <p>문장에서 Query 토큰을 클릭하고 Attention Head를 전환해 어떤 단어에 주의가 집중되는지 확인하세요.</p>
        </div>
        <div class="sim-btn-group" id="att-scenarios">
          ${SCENARIOS.map((s, i) => `<button class="sim-btn ${i === 0 ? 'active' : ''}" data-sc="${i}">${escapeHtml(s.name)}</button>`).join('')}
        </div>
      </div>

      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
        <div class="sim-btn-group" id="att-heads"></div>
        <div style="font-size:12px;color:var(--muted);">선택된 Query: <b id="att-q-label" style="color:var(--cyan)"></b></div>
      </div>

      <svg id="att-svg" viewBox="0 0 860 220" style="width:100%;max-height:240px;background:var(--surface-elevated);border:1px solid var(--border);border-radius:14px;"></svg>

      <div id="att-bars" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;"></div>
    </div>
  `;

  const svg = mountEl.querySelector('#att-svg');
  const headsWrap = mountEl.querySelector('#att-heads');
  const barsWrap = mountEl.querySelector('#att-bars');

  function renderHeads() {
    headNames = Object.keys(SCENARIOS[scIdx].heads);
    if (!headNames.includes(activeHead)) activeHead = headNames[0];
    headsWrap.innerHTML = headNames
      .map((h) => `<button class="sim-btn ${h === activeHead ? 'active' : ''}" data-head="${escapeHtml(h)}">${escapeHtml(h)}</button>`)
      .join('');
    headsWrap.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeHead = btn.dataset.head;
        renderHeads();
        render();
      });
    });
  }

  function render() {
    const sc = SCENARIOS[scIdx];
    const tokens = sc.tokens;
    const weights = getWeights(sc, activeHead, qIdx);
    mountEl.querySelector('#att-q-label').textContent = `"${tokens[qIdx]}" (Token #${qIdx + 1})`;

    const pad = 42;
    const stepX = (860 - pad * 2) / Math.max(1, tokens.length - 1);
    const yBase = 170;
    const qx = pad + qIdx * stepX;

    let markup = '';
    tokens.forEach((tok, j) => {
      const tx = pad + j * stepX;
      const w = weights[j];
      const arcH = Math.min(135, 36 + Math.abs(qx - tx) * 0.25);
      const midX = (qx + tx) / 2;
      const d = j === qIdx
        ? `M ${qx - 10} ${yBase - 22} C ${qx - 25} ${yBase - 72}, ${qx + 25} ${yBase - 72}, ${qx + 10} ${yBase - 22}`
        : `M ${qx} ${yBase - 22} Q ${midX} ${yBase - 22 - arcH}, ${tx} ${yBase - 22}`;
      markup += `<path d="${d}" fill="none" stroke="var(--cyan)" stroke-width="${(1 + w * 9).toFixed(1)}" opacity="${Math.max(0.1, w * 1.45).toFixed(2)}" />`;
    });

    tokens.forEach((tok, j) => {
      const tx = pad + j * stepX;
      const w = weights[j];
      const isQ = j === qIdx;
      const boxW = Math.min(78, Math.max(52, tok.length * 9 + 14));
      markup += `
        <g data-tidx="${j}" style="cursor:pointer;">
          <rect x="${tx - boxW / 2}" y="${yBase - 18}" width="${boxW}" height="34" rx="9"
            fill="${isQ ? 'var(--cyan)' : 'var(--node-bg)'}"
            stroke="${isQ ? 'var(--cyan)' : 'var(--border-strong)'}" stroke-width="${isQ ? 2 : 1.4}" />
          <text x="${tx}" y="${yBase + 3}" text-anchor="middle" font-size="12" font-weight="700"
            fill="${isQ ? '#062134' : 'var(--text-strong)'}">${escapeHtml(tok)}</text>
          <text x="${tx}" y="${yBase + 32}" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)"
            fill="${w > 0.2 ? 'var(--cyan)' : 'var(--muted)'}">${(w * 100).toFixed(0)}%</text>
        </g>
      `;
    });

    svg.innerHTML = markup;
    svg.querySelectorAll('g[data-tidx]').forEach((g) => {
      g.addEventListener('click', () => {
        qIdx = Number(g.dataset.tidx);
        render();
      });
    });

    const top3 = tokens
      .map((t, i) => ({ t, w: weights[i] }))
      .sort((a, b) => b.w - a.w)
      .slice(0, 4);
    barsWrap.innerHTML = top3
      .map((item, rank) => `
        <div class="sim-metric">
          <div class="m-label">Top ${rank + 1} 주목 토큰</div>
          <div class="m-val" style="font-size:15px;">${escapeHtml(item.t)} <span style="color:var(--emerald)">${(item.w * 100).toFixed(1)}%</span></div>
        </div>
      `)
      .join('');
  }

  mountEl.querySelectorAll('#att-scenarios button').forEach((btn) => {
    btn.addEventListener('click', () => {
      scIdx = Number(btn.dataset.sc);
      qIdx = SCENARIOS[scIdx].defaultIdx;
      mountEl.querySelectorAll('#att-scenarios button').forEach((b) => b.classList.toggle('active', b === btn));
      renderHeads();
      render();
    });
  });

  renderHeads();
  render();
  return { unmount() {} };
}
