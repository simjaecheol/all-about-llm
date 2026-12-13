import { escapeHtml } from '../../app/ui/shell.js';

const MODELS = [
  { id: '7b', label: '7B (경량)', paramsB: 7 },
  { id: '32b', label: '32B (중형)', paramsB: 32 },
  { id: '70b', label: '70B (대형)', paramsB: 70 },
  { id: '405b', label: '405B (초대형)', paramsB: 405 },
];

const PRECISIONS = [
  { id: 'fp32', label: 'FP32 (32-bit)', bits: 32, quality: '100% (원본)', speed: '1.0x', note: '학습·연구용 기준 정밀도' },
  { id: 'fp16', label: 'FP16 / BF16', bits: 16, quality: '99.9%', speed: '1.8x', note: '표준 추론 정밀도 (메모리 절반)' },
  { id: 'fp8', label: 'FP8 (8-bit)', bits: 8, quality: '99.5%', speed: '2.9x', note: 'H100/B200 네이티브 고속 서빙' },
  { id: 'int4', label: 'INT4 (AWQ/GPTQ/GGUF)', bits: 4.5, quality: '98.2%', speed: '3.8x', note: '실무 가성비 표준 (메모리 ~1/4)' },
  { id: 'int3', label: '3-bit (EXL2/TurboQuant)', bits: 3.2, quality: '96.5%', speed: '4.4x', note: '극한 VRAM 절감 · 긴 문맥 KV 압축' },
];

export function createQuantizationSim(mountEl) {
  let modelIdx = 2; // 70B default
  let precIdx = 3; // INT4 default

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 06 · QUANTIZATION</div>
          <h2>모델 크기별 양자화 VRAM 압축 &amp; GPU 적합성 계산기</h2>
          <p>파라미터 크기와 비트 정밀도를 조합해 필요한 VRAM과 구동 가능한 GPU 구성을 즉시 확인하세요.</p>
        </div>
      </div>

      <div class="sim-controls-row">
        <div class="sim-field">
          <label><span>모델 파라미터 크기</span></label>
          <div class="sim-btn-group" id="q-models">
            ${MODELS.map((m, i) => `<button class="sim-btn ${i === modelIdx ? 'active' : ''}" data-m="${i}">${escapeHtml(m.label)}</button>`).join('')}
          </div>
        </div>
        <div class="sim-field">
          <label><span>양자화 정밀도 (Precision)</span></label>
          <div class="sim-btn-group" id="q-precs">
            ${PRECISIONS.map((p, i) => `<button class="sim-btn ${i === precIdx ? 'active' : ''}" data-p="${i}">${escapeHtml(p.label)}</button>`).join('')}
          </div>
        </div>
      </div>

      <div style="background:var(--surface-elevated);border:1px solid var(--border);border-radius:12px;padding:16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <span style="font-size:12.5px;font-weight:700;">FP16 대비 가중치 메모리 점유율 (KV Cache 오버헤드 포함 약 +15%)</span>
          <b id="q-vram-text" style="font-family:var(--font-mono);color:var(--cyan);"></b>
        </div>
        <div style="height:28px;background:rgba(148,163,184,0.16);border-radius:9px;overflow:hidden;position:relative;">
          <div id="q-bar" style="height:100%;background:linear-gradient(90deg,var(--cyan),var(--emerald));transition:width .25s ease;border-radius:9px;"></div>
        </div>
        <div id="q-bits" style="display:flex;gap:3px;margin-top:12px;flex-wrap:wrap;"></div>
        <div id="q-note" style="font-size:12.5px;color:var(--muted);margin-top:10px;"></div>
      </div>

      <div class="sim-metric-grid">
        <div class="sim-metric"><div class="m-label">필요 VRAM (추정)</div><div class="m-val" id="q-m-vram">0 GB</div></div>
        <div class="sim-metric"><div class="m-label">추천 GPU 구성</div><div class="m-val" style="font-size:14px;color:var(--emerald)" id="q-m-gpu">-</div></div>
        <div class="sim-metric"><div class="m-label">추론 속도 배수</div><div class="m-val" style="color:var(--indigo)" id="q-m-spd">-</div></div>
        <div class="sim-metric"><div class="m-label">정확도 보존율</div><div class="m-val" style="color:var(--amber)" id="q-m-qual">-</div></div>
      </div>
    </div>
  `;

  function recommendGpu(gb) {
    if (gb <= 8) return '단일 노트북 / RTX 4060 (8~12GB)';
    if (gb <= 24) return '단일 RTX 4090 / Mac 32GB';
    if (gb <= 48) return '단일 A6000 (48GB) / Mac 64GB';
    if (gb <= 80) return '단일 A100 / H100 (80GB)';
    if (gb <= 160) return '2× H100 (160GB)';
    if (gb <= 320) return '4× H100 (320GB)';
    return '8× H100 / 멀티노드 클러스터';
  }

  function render() {
    const m = MODELS[modelIdx];
    const p = PRECISIONS[precIdx];
    const weightsGB = (m.paramsB * p.bits) / 8;
    const totalGB = weightsGB * 1.15;
    const fp32GB = (m.paramsB * 32) / 8 * 1.15;
    const pct = Math.min(100, (totalGB / fp32GB) * 100);

    mountEl.querySelector('#q-bar').style.width = `${pct.toFixed(1)}%`;
    mountEl.querySelector('#q-vram-text').textContent = `${totalGB.toFixed(1)} GB (FP32 대비 ${(100 - pct).toFixed(0)}% 절감)`;
    mountEl.querySelector('#q-m-vram').textContent = `${totalGB.toFixed(1)} GB`;
    mountEl.querySelector('#q-m-gpu').textContent = recommendGpu(totalGB);
    mountEl.querySelector('#q-m-spd').textContent = p.speed;
    mountEl.querySelector('#q-m-qual').textContent = p.quality;
    mountEl.querySelector('#q-note').textContent = `특징: ${p.note}`;

    const activeBits = Math.round(p.bits);
    mountEl.querySelector('#q-bits').innerHTML = Array.from({ length: 32 }, (_, i) => `
      <span style="width:18px;height:14px;border-radius:3px;font-size:8px;display:inline-flex;align-items:center;justify-content:center;font-family:var(--font-mono);background:${i < activeBits ? 'var(--cyan)' : 'rgba(148,163,184,0.16)'};color:${i < activeBits ? '#062134' : 'transparent'};">${i < activeBits ? '1' : '0'}</span>
    `).join('');
  }

  mountEl.querySelectorAll('#q-models button').forEach((btn) => {
    btn.addEventListener('click', () => {
      modelIdx = Number(btn.dataset.m);
      mountEl.querySelectorAll('#q-models button').forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  mountEl.querySelectorAll('#q-precs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      precIdx = Number(btn.dataset.p);
      mountEl.querySelectorAll('#q-precs button').forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  render();
  return { unmount() {} };
}
