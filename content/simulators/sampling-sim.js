import { escapeHtml } from '../../app/ui/shell.js';

const CANDIDATES = [
  { token: '"따뜻하다"', logit: 4.3 },
  { token: '"포근하다"', logit: 3.7 },
  { token: '"화창하다"', logit: 2.9 },
  { token: '"변덕스럽다"', logit: 2.1 },
  { token: '"쌀쌀하다"', logit: 1.5 },
  { token: '"우주적이다"', logit: 0.4 },
];

export function createSamplingSim(mountEl) {
  let temp = 0.7;
  let topK = 5;
  let topP = 0.9;
  let lastPicked = null;

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 04 · DECODING &amp; SAMPLING</div>
          <h2>Temperature · Top-k · Top-p 확률 분포 시뮬레이터</h2>
          <p>프롬프트: <b>"서울의 봄 날씨는 정말 ___"</b> — 슬라이더를 조절해 후보 토큰 확률이 어떻게 변하는지 확인하세요.</p>
        </div>
        <button class="dock-btn primary" id="btn-sample-roll">🎲 토큰 1회 샘플링</button>
      </div>

      <div id="samp-bars" style="display:flex;flex-direction:column;gap:9px;"></div>

      <div class="sim-controls-row">
        <div class="sim-field">
          <label><span>Temperature (T)</span><b id="val-t" style="color:var(--cyan)">0.70</b></label>
          <input id="rng-t" type="range" min="0.1" max="2.0" step="0.05" value="0.7" />
        </div>
        <div class="sim-field">
          <label><span>Top-k (최대 후보 수)</span><b id="val-k" style="color:var(--indigo)">5</b></label>
          <input id="rng-k" type="range" min="1" max="6" step="1" value="5" />
        </div>
        <div class="sim-field">
          <label><span>Top-p (누적 확률 컷)</span><b id="val-p" style="color:var(--emerald)">0.90</b></label>
          <input id="rng-p" type="range" min="0.25" max="1.0" step="0.05" value="0.9" />
        </div>
      </div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">활성 후보 수</div><div class="m-val" id="m-active">0</div></div>
        <div class="sim-metric"><div class="m-label">분포 엔트로피(창의성)</div><div class="m-val" id="m-ent">0</div></div>
        <div class="sim-metric"><div class="m-label">최근 샘플링 결과</div><div class="m-val" style="font-size:15px;color:var(--emerald)" id="m-pick">버튼을 눌러 체험</div></div>
      </div>
    </div>
  `;

  function compute() {
    const exps = CANDIDATES.map((c) => Math.exp(c.logit / temp));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = CANDIDATES.map((c, i) => ({ ...c, rawP: exps[i] / sum }));

    let cum = 0;
    const filtered = probs.map((item, idx) => {
      const passK = idx < topK;
      const passP = idx === 0 || cum < topP;
      const kept = passK && passP;
      cum += item.rawP;
      return { ...item, kept };
    });

    const keptSum = filtered.filter((x) => x.kept).reduce((a, b) => a + b.rawP, 0);
    return filtered.map((x) => ({ ...x, finalP: x.kept ? x.rawP / keptSum : 0 }));
  }

  function render() {
    const dist = compute();
    mountEl.querySelector('#val-t').textContent = temp.toFixed(2);
    mountEl.querySelector('#val-k').textContent = String(topK);
    mountEl.querySelector('#val-p').textContent = topP.toFixed(2);

    const bars = mountEl.querySelector('#samp-bars');
    bars.innerHTML = dist
      .map((item) => {
        const pct = (item.finalP * 100).toFixed(1);
        const isPicked = lastPicked === item.token;
        return `
          <div style="display:grid;grid-template-columns:108px 1fr 78px;align-items:center;gap:10px;opacity:${item.kept ? 1 : 0.35};">
            <div style="font-size:13px;font-weight:700;color:${isPicked ? 'var(--emerald)' : 'var(--text-strong)'};">${escapeHtml(item.token)}</div>
            <div style="height:24px;background:var(--surface-elevated);border-radius:8px;overflow:hidden;border:1px solid ${isPicked ? 'var(--emerald)' : 'var(--border)'};">
              <div style="height:100%;width:${item.kept ? pct : (item.rawP * 100).toFixed(1)}%;background:${item.kept ? (isPicked ? 'var(--emerald)' : 'linear-gradient(90deg,var(--cyan),var(--indigo))') : 'var(--muted)'};transition:width .2s;"></div>
            </div>
            <div style="text-align:right;font-family:var(--font-mono);font-size:12px;">${item.kept ? `${pct}%` : '차단됨'}</div>
          </div>
        `;
      })
      .join('');

    const active = dist.filter((x) => x.kept);
    const entropy = -active.reduce((acc, x) => acc + (x.finalP > 0 ? x.finalP * Math.log2(x.finalP) : 0), 0);
    mountEl.querySelector('#m-active').textContent = `${active.length} / ${CANDIDATES.length}`;
    mountEl.querySelector('#m-ent').textContent = `${entropy.toFixed(2)} bits`;
    if (lastPicked) mountEl.querySelector('#m-pick').textContent = lastPicked;
  }

  mountEl.querySelector('#rng-t').addEventListener('input', (e) => { temp = parseFloat(e.target.value); render(); });
  mountEl.querySelector('#rng-k').addEventListener('input', (e) => { topK = parseInt(e.target.value, 10); render(); });
  mountEl.querySelector('#rng-p').addEventListener('input', (e) => { topP = parseFloat(e.target.value, 10); render(); });
  mountEl.querySelector('#btn-sample-roll').addEventListener('click', () => {
    const dist = compute().filter((x) => x.kept);
    let r = Math.random();
    let chosen = dist[0].token;
    for (const item of dist) {
      r -= item.finalP;
      if (r <= 0) { chosen = item.token; break; }
    }
    lastPicked = chosen;
    render();
  });

  render();
  return { unmount() {} };
}
