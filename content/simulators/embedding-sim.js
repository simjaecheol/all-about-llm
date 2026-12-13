import { escapeHtml } from '../../app/ui/shell.js';

const WORDS = [
  { id: 'king', label: '왕 (King)', x: 0.78, y: 0.84, group: '왕족', color: '#38bdf8' },
  { id: 'queen', label: '여왕 (Queen)', x: 0.84, y: 0.42, group: '왕족', color: '#38bdf8' },
  { id: 'man', label: '남자 (Man)', x: 0.34, y: 0.80, group: '사람', color: '#818cf8' },
  { id: 'woman', label: '여자 (Woman)', x: 0.40, y: 0.38, group: '사람', color: '#818cf8' },
  { id: 'seoul', label: '서울 (Seoul)', x: -0.76, y: 0.64, group: '도시', color: '#34d399' },
  { id: 'tokyo', label: '도쿄 (Tokyo)', x: -0.68, y: 0.24, group: '도시', color: '#34d399' },
  { id: 'korea', label: '한국 (Korea)', x: -0.34, y: 0.68, group: '국가', color: '#fbbf24' },
  { id: 'japan', label: '일본 (Japan)', x: -0.26, y: 0.28, group: '국가', color: '#fbbf24' },
  { id: 'apple', label: '사과 (Apple)', x: 0.12, y: -0.78, group: '과일', color: '#fb7185' },
  { id: 'banana', label: '바나나 (Banana)', x: 0.26, y: -0.68, group: '과일', color: '#fb7185' },
];

function cosSim(a, b) {
  const dot = a.x * b.x + a.y * b.y;
  const na = Math.hypot(a.x, a.y);
  const nb = Math.hypot(b.x, b.y);
  return na && nb ? dot / (na * nb) : 0;
}

export function createEmbeddingSim(mountEl) {
  let selectedId = 'king';
  let analogy = null; // 'royal' | 'capital' | null

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 02 · EMBEDDING SPACE</div>
          <h2>2D 의미 벡터 공간 &amp; 코사인 유사도 탐색기</h2>
          <p>단어를 클릭해 다른 단어들과의 코사인 유사도를 비교하거나, 벡터 유추 연산(왕 - 남자 + 여자 ≈ 여왕)을 확인하세요.</p>
        </div>
        <div class="sim-btn-group">
          <button class="sim-btn" id="btn-an-royal">왕 − 남자 + 여자</button>
          <button class="sim-btn" id="btn-an-cap">서울 − 한국 + 일본</button>
          <button class="sim-btn active" id="btn-an-none">자유 탐색</button>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1.25fr 0.95fr;gap:16px;align-items:center;">
        <svg id="emb-svg" viewBox="-120 -120 240 240" style="width:100%;max-height:330px;background:var(--surface-elevated);border:1px solid var(--border);border-radius:14px;"></svg>
        <div id="emb-info" style="display:flex;flex-direction:column;gap:8px;"></div>
      </div>
    </div>
  `;

  const svg = mountEl.querySelector('#emb-svg');
  const info = mountEl.querySelector('#emb-info');

  function setAnalogy(mode, btn) {
    analogy = mode;
    mountEl.querySelectorAll('.sim-head .sim-btn').forEach((b) => b.classList.toggle('active', b === btn));
    if (mode === 'royal') selectedId = 'queen';
    if (mode === 'capital') selectedId = 'tokyo';
    render();
  }

  mountEl.querySelector('#btn-an-royal').addEventListener('click', (e) => setAnalogy('royal', e.currentTarget));
  mountEl.querySelector('#btn-an-cap').addEventListener('click', (e) => setAnalogy('capital', e.currentTarget));
  mountEl.querySelector('#btn-an-none').addEventListener('click', (e) => setAnalogy(null, e.currentTarget));

  function render() {
    const sel = WORDS.find((w) => w.id === selectedId) || WORDS[0];
    let markup = `
      <line x1="-115" y1="0" x2="115" y2="0" stroke="var(--border)" stroke-width="0.8" stroke-dasharray="3 3" />
      <line x1="0" y1="-115" x2="0" y2="115" stroke="var(--border)" stroke-width="0.8" stroke-dasharray="3 3" />
    `;

    // Vector arrow for selected word
    markup += `<line x1="0" y1="0" x2="${sel.x * 100}" y2="${-sel.y * 100}" stroke="${sel.color}" stroke-width="2" opacity="0.85" />`;

    if (analogy === 'royal') {
      const [k, m, w, q] = ['king', 'man', 'woman', 'queen'].map((id) => WORDS.find((x) => x.id === id));
      markup += `
        <line x1="${m.x*100}" y1="${-m.y*100}" x2="${w.x*100}" y2="${-w.y*100}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="4 3"/>
        <line x1="${k.x*100}" y1="${-k.y*100}" x2="${q.x*100}" y2="${-q.y*100}" stroke="#38bdf8" stroke-width="2.4" stroke-dasharray="4 3"/>
      `;
    } else if (analogy === 'capital') {
      const [s, k, j, t] = ['seoul', 'korea', 'japan', 'tokyo'].map((id) => WORDS.find((x) => x.id === id));
      markup += `
        <line x1="${k.x*100}" y1="${-k.y*100}" x2="${j.x*100}" y2="${-j.y*100}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="4 3"/>
        <line x1="${s.x*100}" y1="${-s.y*100}" x2="${t.x*100}" y2="${-t.y*100}" stroke="#34d399" stroke-width="2.4" stroke-dasharray="4 3"/>
      `;
    }

    WORDS.forEach((w) => {
      const px = w.x * 100;
      const py = -w.y * 100;
      const isSel = w.id === sel.id;
      markup += `
        <g data-word="${w.id}" style="cursor:pointer;">
          <circle cx="${px}" cy="${py}" r="${isSel ? 7 : 4.8}" fill="${w.color}" stroke="#fff" stroke-width="${isSel ? 2 : 0.8}" />
          <text x="${px}" y="${py - 9}" text-anchor="middle" fill="var(--text-strong)" font-size="7.2" font-weight="${isSel ? 800 : 600}">${escapeHtml(w.label.split(' ')[0])}</text>
        </g>
      `;
    });

    svg.innerHTML = markup;
    svg.querySelectorAll('g[data-word]').forEach((g) => {
      g.addEventListener('click', () => {
        selectedId = g.dataset.word;
        render();
      });
    });

    const ranked = WORDS.filter((w) => w.id !== sel.id)
      .map((w) => ({ ...w, sim: cosSim(sel, w) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 5);

    info.innerHTML = `
      <div class="sim-metric">
        <div class="m-label">선택된 기준 토큰</div>
        <div class="m-val" style="font-size:16px;color:${sel.color}">${escapeHtml(sel.label)} <span style="font-size:12px;color:var(--muted)">[${sel.x.toFixed(2)}, ${sel.y.toFixed(2)}]</span></div>
      </div>
      ${analogy ? `<div class="explain-tip" style="font-size:12px;">${
        analogy === 'royal'
          ? '성별 이동 벡터(남자 → 여자)를 왕에 평행 이동하면 정확히 여왕 위치에 도달합니다.'
          : '국가 이동 벡터(한국 → 일본)를 서울에 평행 이동하면 도쿄 위치에 도달합니다.'
      }</div>` : ''}
      <div style="font-size:11.5px;font-weight:700;color:var(--muted);margin-top:4px;">코사인 유사도 Top 5</div>
      ${ranked.map((r) => `
        <div style="display:grid;grid-template-columns:88px 1fr 48px;align-items:center;gap:8px;font-size:12.5px;">
          <b>${escapeHtml(r.label.split(' ')[0])}</b>
          <div style="height:12px;background:var(--surface-elevated);border-radius:999px;overflow:hidden;border:1px solid var(--border);">
            <div style="height:100%;width:${Math.max(4, ((r.sim + 1) / 2) * 100).toFixed(0)}%;background:${r.color};border-radius:999px;"></div>
          </div>
          <span style="text-align:right;font-family:var(--font-mono);font-size:11.5px;">${r.sim.toFixed(2)}</span>
        </div>
      `).join('')}
    `;
  }

  render();
  return { unmount() {} };
}
