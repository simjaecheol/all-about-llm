import { escapeHtml } from '../../app/ui/shell.js';

const PRESETS = [
  { label: '한국어+영문 혼합', text: 'LLM은 Transformer 기반의 Attention 메커니즘으로 토큰을 예측합니다.' },
  { label: 'English Prompt', text: 'Tokenization splits unfamiliar words into reusable subword pieces!' },
  { label: 'Python 코드', text: 'def attention(q, k, v): return softmax(q @ k.T) @ v' },
];

const PALETTE = [
  'rgba(56,189,248,0.22)',
  'rgba(129,140,248,0.24)',
  'rgba(52,211,153,0.22)',
  'rgba(251,191,36,0.22)',
  'rgba(251,113,133,0.22)',
];

function hashId(token) {
  let h = 2166136261;
  for (let i = 0; i < token.length; i++) {
    h ^= token.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h) % 98000 + 1000;
}

function tokenize(text, mode) {
  if (!text) return [];
  if (mode === 'char') return [...text];
  if (mode === 'word') return text.match(/\S+|\s+/g) || [];
  // Simulated BPE Subword: splits English into common morphemes/chunks & Korean into 1-2 char subwords
  const raw = text.match(/[A-Za-z]+|[가-힣]+|\d+|\s+|[^\sA-Za-z가-힣\d]/g) || [];
  const out = [];
  raw.forEach((seg) => {
    if (/^\s+$/.test(seg) || seg.length <= 2) {
      out.push(seg);
    } else if (/^[A-Za-z]+$/.test(seg)) {
      if (seg.length <= 6) {
        out.push(seg);
      } else {
        const parts = seg.match(/.{1,4}/g) || [seg];
        out.push(...parts);
      }
    } else if (/^[가-힣]+$/.test(seg)) {
      const parts = seg.match(/.{1,2}/g) || [seg];
      out.push(...parts);
    } else {
      out.push(seg);
    }
  });
  return out;
}

export function createTokenizerSim(mountEl) {
  let mode = 'bpe';
  let text = PRESETS[0].text;

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 01 · TOKENIZATION</div>
          <h2>실시간 토크나이저 분할 체험기</h2>
          <p>텍스트를 직접 입력하거나 토크나이저 방식을 바꿔 서브워드 분할과 토큰 ID 매핑을 확인하세요.</p>
        </div>
        <div class="sim-btn-group" id="tok-modes">
          <button class="sim-btn active" data-mode="bpe">BPE (Subword)</button>
          <button class="sim-btn" data-mode="word">Word 단위</button>
          <button class="sim-btn" data-mode="char">Character 단위</button>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:8px;">
        <div class="sim-btn-group" id="tok-presets">
          ${PRESETS.map((p, i) => `<button class="sim-btn" data-idx="${i}">예시: ${escapeHtml(p.label)}</button>`).join('')}
        </div>
        <input id="tok-input" class="sim-input" type="text" value="${escapeHtml(text)}" placeholder="토큰화할 문장을 입력하세요..." />
      </div>

      <div id="tok-chips" style="display:flex;flex-wrap:wrap;gap:6px;padding:14px;border-radius:12px;background:var(--surface-elevated);border:1px solid var(--border);min-height:84px;align-content:flex-start;"></div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">총 문자 수 (Chars)</div><div class="m-val" id="m-chars">0</div></div>
        <div class="sim-metric"><div class="m-label">총 토큰 수 (Tokens)</div><div class="m-val" id="m-toks">0</div></div>
        <div class="sim-metric"><div class="m-label">압축률 (Chars / Token)</div><div class="m-val" id="m-ratio">0</div></div>
        <div class="sim-metric"><div class="m-label">어휘 전략</div><div class="m-val" style="font-size:14px" id="m-strat">BPE</div></div>
      </div>
    </div>
  `;

  const input = mountEl.querySelector('#tok-input');
  const chips = mountEl.querySelector('#tok-chips');

  function render() {
    const tokens = tokenize(text, mode);
    chips.innerHTML = tokens
      .map((t, i) => {
        const bg = PALETTE[i % PALETTE.length];
        const disp = t === ' ' ? '␣' : t.replace(/ /g, '␣');
        return `<span style="display:inline-flex;flex-direction:column;align-items:center;padding:5px 8px;border-radius:8px;background:${bg};border:1px solid var(--border);font-family:var(--font-mono);">
          <span style="font-size:13.5px;font-weight:700;color:var(--text-strong);">${escapeHtml(disp)}</span>
          <span style="font-size:10px;color:var(--muted);margin-top:2px;">#${hashId(t)}</span>
        </span>`;
      })
      .join('');

    mountEl.querySelector('#m-chars').textContent = text.length;
    mountEl.querySelector('#m-toks').textContent = tokens.length;
    mountEl.querySelector('#m-ratio').textContent = tokens.length ? (text.length / tokens.length).toFixed(2) : '0.00';
    mountEl.querySelector('#m-strat').textContent = mode === 'bpe' ? 'BPE (Subword)' : mode === 'word' ? 'Word (OOV 위험)' : 'Char (시퀀스 폭증)';
  }

  input.addEventListener('input', () => {
    text = input.value;
    render();
  });

  mountEl.querySelectorAll('#tok-modes button').forEach((btn) => {
    btn.addEventListener('click', () => {
      mode = btn.dataset.mode;
      mountEl.querySelectorAll('#tok-modes button').forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  mountEl.querySelectorAll('#tok-presets button').forEach((btn) => {
    btn.addEventListener('click', () => {
      text = PRESETS[Number(btn.dataset.idx)].text;
      input.value = text;
      render();
    });
  });

  render();
  return { unmount() {} };
}
