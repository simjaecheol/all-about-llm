export function createContextBudgetSim(mountEl) {
  const MAX_CTX = 128; // 128K tokens
  const state = { sys: 6, tools: 12, rag: 38, history: 26, output: 16 };

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 08 · CONTEXT ENGINEERING</div>
          <h2>Context Window 예산 배분 &amp; Lost in the Middle 시뮬레이터</h2>
          <p>128K 컨텍스트 창에 각 구성 요소를 배분해 보며 Prefix Cache 구간과 중앙 주의력 감쇠 곡선을 확인하세요.</p>
        </div>
      </div>

      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;">
          <span><b>정적 앞단 (Prefix Cache Hit 영역)</b> → 동적 뒷단</span>
          <b id="ctx-total" style="font-family:var(--font-mono);"></b>
        </div>
        <div id="ctx-bar" style="height:34px;display:flex;border-radius:10px;overflow:hidden;border:1px solid var(--border-strong);background:var(--surface-elevated);"></div>
      </div>

      <div style="background:var(--surface-elevated);border:1px solid var(--border);border-radius:12px;padding:12px 14px;">
        <div style="font-size:11.5px;font-weight:700;color:var(--muted);margin-bottom:4px;">Attention 집중도 곡선 (Lost in the Middle 현상) — 핵심 규칙은 맨 앞, 중요 근거는 질문 직전에 배치</div>
        <svg viewBox="0 0 600 92" style="width:100%;height:86px;">
          <path d="M 15 16 Q 150 22, 300 78 Q 450 22, 585 16" fill="none" stroke="var(--cyan)" stroke-width="3" />
          <circle cx="28" cy="18" r="5" fill="var(--emerald)" />
          <text x="38" y="21" fill="var(--emerald)" font-size="10.5" font-weight="700">앞단 집중 높음 (System)</text>
          <circle cx="300" cy="76" r="5" fill="var(--rose)" />
          <text x="300" y="65" text-anchor="middle" fill="var(--rose)" font-size="10.5" font-weight="700">중간 정보 누락 위험 (Lost in the Middle)</text>
          <circle cx="572" cy="18" r="5" fill="var(--emerald)" />
          <text x="562" y="21" text-anchor="end" fill="var(--emerald)" font-size="10.5" font-weight="700">뒷단 집중 높음 (최근 질문)</text>
        </svg>
      </div>

      <div class="sim-controls-row">
        <div class="sim-field"><label><span style="color:#38bdf8">● System Prompt</span><b id="v-sys">6K</b></label><input id="r-sys" type="range" min="1" max="20" value="6" /></div>
        <div class="sim-field"><label><span style="color:#818cf8">● Tool / MCP 스키마</span><b id="v-tools">12K</b></label><input id="r-tools" type="range" min="0" max="40" value="12" /></div>
        <div class="sim-field"><label><span style="color:#34d399">● RAG 검색 문서</span><b id="v-rag">38K</b></label><input id="r-rag" type="range" min="0" max="80" value="38" /></div>
        <div class="sim-field"><label><span style="color:#fbbf24">● 대화 이력 (History)</span><b id="v-history">26K</b></label><input id="r-history" type="range" min="0" max="60" value="26" /></div>
        <div class="sim-field"><label><span style="color:#fb7185">● 출력 예약 (Max Tokens)</span><b id="v-output">16K</b></label><input id="r-output" type="range" min="4" max="32" value="16" /></div>
      </div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">총 사용량 / 한도</div><div class="m-val" id="m-ctx-use">98K / 128K</div></div>
        <div class="sim-metric"><div class="m-label">Prefix Cache 재사용 비율</div><div class="m-val" style="color:var(--emerald)" id="m-ctx-cache">18%</div></div>
        <div class="sim-metric"><div class="m-label">컨텍스트 상태 진단</div><div class="m-val" style="font-size:14px;" id="m-ctx-diag">안정</div></div>
      </div>
    </div>
  `;

  const segs = [
    { key: 'sys', label: 'Sys', color: '#38bdf8' },
    { key: 'tools', label: 'Tools', color: '#818cf8' },
    { key: 'rag', label: 'RAG', color: '#34d399' },
    { key: 'history', label: 'History', color: '#fbbf24' },
    { key: 'output', label: 'Out', color: '#fb7185' },
  ];

  function render() {
    const total = segs.reduce((a, s) => a + state[s.key], 0);
    const over = total > MAX_CTX;
    const denom = Math.max(MAX_CTX, total);

    mountEl.querySelector('#ctx-bar').innerHTML = segs
      .map((s) => {
        const w = (state[s.key] / denom) * 100;
        return `<div style="width:${w.toFixed(1)}%;background:${s.color};display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;color:#062134;overflow:hidden;white-space:nowrap;">${state[s.key] >= 6 ? `${s.label} ${state[s.key]}K` : ''}</div>`;
      })
      .join('');

    segs.forEach((s) => {
      mountEl.querySelector(`#v-${s.key}`).textContent = `${state[s.key]}K`;
    });

    const inputTot = Math.max(1, total - state.output);
    const cachePct = Math.round(((state.sys + state.tools) / inputTot) * 100);
    mountEl.querySelector('#ctx-total').textContent = `${total}K / ${MAX_CTX}K Tokens`;
    mountEl.querySelector('#m-ctx-use').textContent = `${total}K / ${MAX_CTX}K`;
    mountEl.querySelector('#m-ctx-use').style.color = over ? 'var(--rose)' : 'var(--cyan)';
    mountEl.querySelector('#m-ctx-cache').textContent = `${cachePct}%`;

    const diag = mountEl.querySelector('#m-ctx-diag');
    if (over) {
      diag.textContent = '⚠ 초과! 대화 요약·청크 압축 필요';
      diag.style.color = 'var(--rose)';
    } else if (state.rag > 55) {
      diag.textContent = '⚠ RAG 과다 → Re-ranking으로 축소 권장';
      diag.style.color = 'var(--amber)';
    } else {
      diag.textContent = '✓ 균형 잡힌 컨텍스트 예산';
      diag.style.color = 'var(--emerald)';
    }
  }

  segs.forEach((s) => {
    mountEl.querySelector(`#r-${s.key}`).addEventListener('input', (e) => {
      state[s.key] = parseInt(e.target.value, 10);
      render();
    });
  });

  render();
  return { unmount() {} };
}
