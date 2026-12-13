import { escapeHtml } from '../../app/ui/shell.js';

const FSM_STEPS = [
  {
    state: 'S0 · OBJECT_START',
    emitted: '',
    chosen: '{',
    allowed: ['{'],
    blocked: ['"서울"', '물론이죠', '```json', '123'],
    reason: 'JSON Schema 루트가 Object이므로 오직 "{" 토큰만 허용되고 나머지 10만여 토큰은 Logit = -∞ 마스킹됩니다.',
  },
  {
    state: 'S1 · KEY_CITY',
    emitted: '{',
    chosen: '"city": ',
    allowed: ['"city": '],
    blocked: ['"name":', 'city:', '}', 'null'],
    reason: '필수 키 "city" 구간은 후보가 1개뿐이므로 모델 추론을 건너뛰는 Jump-Forward Decoding으로 즉시 채웁니다.',
  },
  {
    state: 'S2 · STRING_VAL',
    emitted: '{"city": ',
    chosen: '"Seoul"',
    allowed: ['"Seoul"', '"Busan"', '"Tokyo"', '"Paris"'],
    blocked: ['22', 'true', '[1,2]', 'undefined'],
    reason: 'type: "string" 규칙에 따라 따옴표로 닫힌 문자열 토큰만 샘플링 후보에 남습니다.',
  },
  {
    state: 'S3 · KEY_TEMP',
    emitted: '{"city": "Seoul"',
    chosen: ', "temp": ',
    allowed: [', "temp": '],
    blocked: ['}', '"temp":', ';', '입니다'],
    reason: '다음 필수 속성인 "temp"의 구분자(,)와 키 문자열이 FSM 상태 전이로 강제됩니다.',
  },
  {
    state: 'S4 · INT_VAL',
    emitted: '{"city": "Seoul", "temp": ',
    chosen: '22',
    allowed: ['22', '21', '23', '19'],
    blocked: ['"22도"', '"따뜻함"', 'NaN', '약 22'],
    reason: 'type: "integer" 제약으로 "22도" 같은 문자열 토큰 확률이 0으로 차단되어 파싱 에러가 원천 봉쇄됩니다.',
  },
  {
    state: 'S5 · OBJECT_END',
    emitted: '{"city": "Seoul", "temp": 22',
    chosen: '}',
    allowed: ['}'],
    blocked: [', "extra":', '입니다!', '```'],
    reason: 'additionalProperties: false 스키마에 따라 "}"로 깔끔히 닫고 생성을 종료합니다 (문법 준수율 100%).',
  },
];

export function createStructuredSim(mountEl) {
  let stepIdx = 0;

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 07 · CONSTRAINED DECODING (FSM)</div>
          <h2>유한 상태 머신(FSM) 토큰 마스킹 실시간 데모</h2>
          <p>스키마 <code>{"city": string, "temp": integer}</code> 생성 시 매 스텝 허용/차단되는 토큰을 단계별로 확인하세요.</p>
        </div>
        <div class="sim-btn-group">
          <button class="sim-btn" id="fsm-prev">◀ 이전 토큰</button>
          <button class="sim-btn active" id="fsm-next">다음 토큰 생성 ▶</button>
          <button class="sim-btn" id="fsm-reset">↺ 처음부터</button>
        </div>
      </div>

      <div style="background:var(--surface-elevated);border:1px solid var(--border);border-radius:12px;padding:14px 16px;font-family:var(--font-mono);font-size:15px;">
        <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">현재 생성된 JSON 스트림</div>
        <span id="fsm-emitted" style="color:var(--text-strong);"></span><span id="fsm-chosen" style="background:var(--cyan-soft);color:var(--cyan);padding:2px 6px;border-radius:6px;border:1px solid var(--cyan);font-weight:700;"></span>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;">
        <div style="background:var(--emerald-soft);border:1px solid rgba(52,211,153,0.38);border-radius:12px;padding:14px;">
          <div style="font-size:12px;font-weight:800;color:var(--emerald);margin-bottom:8px;">✓ 허용된 토큰 (Logit 유지)</div>
          <div id="fsm-allowed" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
        </div>
        <div style="background:var(--rose-soft);border:1px solid rgba(251,113,133,0.38);border-radius:12px;padding:14px;">
          <div style="font-size:12px;font-weight:800;color:var(--rose);margin-bottom:8px;">✕ 차단된 토큰 (Logit = −∞ 마스킹)</div>
          <div id="fsm-blocked" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
        </div>
      </div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">현재 FSM 상태</div><div class="m-val" style="font-size:14px;" id="fsm-state"></div></div>
        <div class="sim-metric" style="grid-column:span 2;"><div class="m-label">제약 원리 설명</div><div id="fsm-reason" style="font-size:12.8px;color:var(--text);margin-top:4px;line-height:1.48;"></div></div>
      </div>
    </div>
  `;

  function render() {
    const s = FSM_STEPS[stepIdx];
    mountEl.querySelector('#fsm-emitted').textContent = s.emitted;
    mountEl.querySelector('#fsm-chosen').textContent = s.chosen;
    mountEl.querySelector('#fsm-state').textContent = `${s.state} (${stepIdx + 1}/${FSM_STEPS.length})`;
    mountEl.querySelector('#fsm-reason').textContent = s.reason;

    mountEl.querySelector('#fsm-allowed').innerHTML = s.allowed
      .map((t) => `<span style="padding:4px 9px;border-radius:7px;background:var(--surface-solid);border:1px solid var(--emerald);font-family:var(--font-mono);font-size:12.5px;color:var(--emerald);font-weight:700;">${escapeHtml(t)}</span>`)
      .join('');
    mountEl.querySelector('#fsm-blocked').innerHTML = s.blocked
      .map((t) => `<span style="padding:4px 9px;border-radius:7px;background:var(--surface-solid);border:1px solid var(--rose);font-family:var(--font-mono);font-size:12.5px;color:var(--rose);text-decoration:line-through;opacity:.75;">${escapeHtml(t)}</span>`)
      .join('');
  }

  mountEl.querySelector('#fsm-next').addEventListener('click', () => { stepIdx = (stepIdx + 1) % FSM_STEPS.length; render(); });
  mountEl.querySelector('#fsm-prev').addEventListener('click', () => { stepIdx = (stepIdx - 1 + FSM_STEPS.length) % FSM_STEPS.length; render(); });
  mountEl.querySelector('#fsm-reset').addEventListener('click', () => { stepIdx = 0; render(); });

  render();
  return { unmount() {} };
}
