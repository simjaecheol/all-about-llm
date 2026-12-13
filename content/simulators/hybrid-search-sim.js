import { escapeHtml } from '../../app/ui/shell.js';

const QUERIES = [
  {
    id: 'err',
    label: '고유 코드 질의: "ERR-5042 결제 타임아웃 해결법"',
    docs: [
      { id: 'D1', title: '결제 게이트웨이 오류 코드 ERR-5042 복구 매뉴얼', dense: 0.72, bm25: 0.98, rerank: 0.97, tag: '정답 문서' },
      { id: 'D2', title: '온라인 결제 지연 및 사용자 UX 개선 가이드', dense: 0.91, bm25: 0.34, rerank: 0.52, tag: '의미 유사' },
      { id: 'D3', title: 'API 타임아웃 재시도(Exponential Backoff) 설계', dense: 0.85, bm25: 0.56, rerank: 0.78, tag: '보조 근거' },
      { id: 'D4', title: '일반 장애 대응 프로세스 및 알림 채널', dense: 0.64, bm25: 0.25, rerank: 0.31, tag: '노이즈' },
    ],
  },
  {
    id: 'sem',
    label: '의미 중심 질의: "자동차 연비를 아끼는 운전 습관"',
    docs: [
      { id: 'D1', title: '차량 연료 효율을 높이는 친환경 에코 드라이빙 팁', dense: 0.96, bm25: 0.21, rerank: 0.96, tag: '정답 문서' },
      { id: 'D2', title: '고속도로 주행 시 타이어 공기압과 에너지 절감', dense: 0.88, bm25: 0.18, rerank: 0.84, tag: '보조 근거' },
      { id: 'D3', title: '자동차 보험료 아끼는 특약 비교 가이드', dense: 0.54, bm25: 0.89, rerank: 0.29, tag: '키워드 함정' },
      { id: 'D4', title: '운전 면허 갱신 절차 안내', dense: 0.41, bm25: 0.62, rerank: 0.15, tag: '노이즈' },
    ],
  },
];

export function createHybridSearchSim(mountEl) {
  let qIdx = 0;
  let mode = 'hybrid_rerank'; // 'dense' | 'bm25' | 'hybrid' | 'hybrid_rerank'

  mountEl.innerHTML = `
    <div class="sim-card">
      <div class="sim-head">
        <div>
          <div class="eyebrow">SIMULATOR 09 · HYBRID SEARCH &amp; RE-RANKING</div>
          <h2>Dense vs BM25 vs RRF 하이브리드 + Re-ranker 순위 비교</h2>
          <p>질문 유형과 검색 파이프라인을 전환해 왜 하이브리드 검색 + Cross-Encoder 리랭킹이 RAG 표준인지 확인하세요.</p>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:10px;">
        <div class="sim-btn-group" id="hs-queries">
          ${QUERIES.map((q, i) => `<button class="sim-btn ${i === 0 ? 'active' : ''}" data-q="${i}">${escapeHtml(q.label)}</button>`).join('')}
        </div>
        <div class="sim-btn-group" id="hs-modes">
          <button class="sim-btn" data-m="dense">1. Dense(벡터) 단독</button>
          <button class="sim-btn" data-m="bm25">2. BM25(키워드) 단독</button>
          <button class="sim-btn" data-m="hybrid">3. RRF 하이브리드 결합</button>
          <button class="sim-btn active" data-m="hybrid_rerank">4. 하이브리드 + Cross-Encoder 리랭킹</button>
        </div>
      </div>

      <div id="hs-list" style="display:flex;flex-direction:column;gap:8px;"></div>
      <div id="hs-insight" class="explain-tip"></div>
    </div>
  `;

  function scoreDoc(doc, denseRank, bm25Rank) {
    if (mode === 'dense') return doc.dense;
    if (mode === 'bm25') return doc.bm25;
    if (mode === 'hybrid') return (1 / (60 + denseRank) + 1 / (60 + bm25Rank)) * 31;
    return doc.rerank;
  }

  function render() {
    const q = QUERIES[qIdx];
    const denseOrder = [...q.docs].sort((a, b) => b.dense - a.dense).map((d) => d.id);
    const bm25Order = [...q.docs].sort((a, b) => b.bm25 - a.bm25).map((d) => d.id);

    const ranked = q.docs
      .map((d) => ({
        ...d,
        score: scoreDoc(d, denseOrder.indexOf(d.id) + 1, bm25Order.indexOf(d.id) + 1),
      }))
      .sort((a, b) => b.score - a.score);

    mountEl.querySelector('#hs-list').innerHTML = ranked
      .map((d, idx) => {
        const isAnswer = d.tag === '정답 문서';
        return `
          <div style="display:grid;grid-template-columns:40px 1fr 84px 72px;align-items:center;gap:10px;padding:11px 14px;border-radius:10px;background:var(--surface-elevated);border:1px solid ${idx === 0 && isAnswer ? 'var(--emerald)' : 'var(--border)'};">
            <span style="font-family:var(--font-mono);font-weight:800;font-size:15px;color:${idx === 0 ? 'var(--cyan)' : 'var(--muted)'};">#${idx + 1}</span>
            <div>
              <div style="font-size:13.5px;font-weight:700;color:var(--text-strong);">${escapeHtml(d.title)}</div>
              <div style="font-size:11px;color:var(--muted);margin-top:2px;">Dense ${d.dense.toFixed(2)} · BM25 ${d.bm25.toFixed(2)} · Re-rank ${d.rerank.toFixed(2)}</div>
            </div>
            <span style="font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;text-align:center;background:${isAnswer ? 'var(--emerald-soft)' : 'var(--indigo-soft)'};color:${isAnswer ? 'var(--emerald)' : 'var(--muted)'};">${escapeHtml(d.tag)}</span>
            <span style="text-align:right;font-family:var(--font-mono);font-size:13.5px;font-weight:800;color:var(--cyan);">${d.score.toFixed(2)}</span>
          </div>
        `;
      })
      .join('');

    const insight = mountEl.querySelector('#hs-insight');
    if (mode === 'dense') {
      insight.textContent = qIdx === 0
        ? 'Dense 단독은 의미는 비슷하지만 "ERR-5042" 정확한 코드 일치를 놓쳐 정답 문서가 3위로 밀립니다.'
        : 'Dense 단독은 "자동차↔차량", "연비↔연료 효율" 같은 동의어·의미 매칭에 매우 강력합니다.';
    } else if (mode === 'bm25') {
      insight.textContent = qIdx === 0
        ? 'BM25 단독은 "ERR-5042" 고유 코드를 정확히 1위로 포착합니다.'
        : 'BM25 단독은 동의어를 이해하지 못해 "자동차·아끼는" 단어가 겹치는 보험 문서(키워드 함정)를 1위로 잘못 뽑습니다.';
    } else if (mode === 'hybrid') {
      insight.textContent = 'RRF(Reciprocal Rank Fusion)가 Dense와 BM25 순위를 결합해 두 질문 모두에서 정답 문서를 안정적으로 최상위권에 올립니다.';
    } else {
      insight.textContent = '1차 하이브리드 후보를 Cross-Encoder Re-ranker가 질문-문서 쌍으로 정밀 재채점해 정답을 압도적 1위로 확정하고 노이즈를 완벽히 걸러냅니다.';
    }
  }

  mountEl.querySelectorAll('#hs-queries button').forEach((btn) => {
    btn.addEventListener('click', () => {
      qIdx = Number(btn.dataset.q);
      mountEl.querySelectorAll('#hs-queries button').forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  mountEl.querySelectorAll('#hs-modes button').forEach((btn) => {
    btn.addEventListener('click', () => {
      mode = btn.dataset.m;
      mountEl.querySelectorAll('#hs-modes button').forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  render();
  return { unmount() {} };
}
