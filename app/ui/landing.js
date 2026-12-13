import { TRACKS, ROLES } from '../../content/catalog.js';
import { escapeHtml } from './shell.js';

export function renderLanding(container) {
  let activeRole = 'all';

  function draw() {
    const roleObj = ROLES.find((r) => r.id === activeRole) || ROLES[0];
    const focusSet = roleObj.tracks ? new Set(roleObj.tracks) : null;

    container.innerHTML = `
      <div class="landing-wrap">
        <section class="hero-bar">
          <div class="hero-copy">
            <div class="eyebrow">INTERACTIVE VISUAL KNOWLEDGE HUB · 7 TRACKS · 30 TOPICS</div>
            <h1>LLM의 원리와 흐름을 <span style="color:var(--cyan)">눈으로 보고 직접 조작</span>하며 이해하기</h1>
            <p>긴 텍스트 대신 <b>9개의 인터랙티브 시뮬레이터(⚡)</b>와 <b>21개의 스텝별 흐름 애니메이션(▶)</b>으로 LLM 기초부터 학습, 추론 최적화, RAG, 에이전트, 보안까지 핵심 메커니즘을 직관적으로 탐색합니다.</p>
          </div>
          <div class="role-pills" role="tablist" aria-label="역할별 추천 경로">
            ${ROLES.map((r) => `
              <button class="role-pill ${r.id === activeRole ? 'active' : ''}" data-role="${r.id}">${escapeHtml(r.label)}</button>
            `).join('')}
          </div>
        </section>

        <section class="pipeline-strip">
          <div class="eyebrow" style="margin-bottom:8px;">END-TO-END ARCHITECTURE FLOW ${roleObj.desc ? `· ${escapeHtml(roleObj.desc)}` : ''}</div>
          <div class="pipeline-nodes">
            ${TRACKS.map((tr, idx) => {
              const isFocus = !focusSet || focusSet.has(tr.id);
              const cls = focusSet ? (isFocus ? 'highlight' : 'dim') : '';
              const first = tr.topics[0];
              return `
                ${idx > 0 ? '<span class="pipe-arrow">→</span>' : ''}
                <a class="pipe-node ${cls}" href="#/${tr.id}/${first.id}">
                  <div class="pipe-num">${escapeHtml(tr.num)}</div>
                  <div class="pipe-name">${escapeHtml(tr.shortTitle || tr.title)}</div>
                </a>
              `;
            }).join('')}
          </div>
        </section>

        <section class="track-grid">
          ${TRACKS.map((tr) => {
            const isFocus = !focusSet || focusSet.has(tr.id);
            const cls = focusSet ? (isFocus ? 'highlight' : 'dim') : '';
            return `
              <article class="track-card ${cls}">
                <div class="track-card-head">
                  <div>
                    <div class="eyebrow">TRACK ${escapeHtml(tr.num)}</div>
                    <h2>${escapeHtml(tr.title)}</h2>
                  </div>
                  <span style="font-size:12px;color:var(--muted);font-family:var(--font-mono)">${tr.topics.length}개</span>
                </div>
                <p>${escapeHtml(tr.description)}</p>
                <div class="topic-chips">
                  ${tr.topics.map((t) => `
                    <a class="topic-link" href="#/${tr.id}/${t.id}">
                      <span>${escapeHtml(t.title)}</span>
                      <span class="${t.mode === 'simulator' ? 'badge-sim' : 'badge-flow'}">
                        ${t.mode === 'simulator' ? '⚡ 시뮬레이터' : '▶ Flow'}
                      </span>
                    </a>
                  `).join('')}
                </div>
              </article>
            `;
          }).join('')}
        </section>
      </div>
    `;

    container.querySelectorAll('.role-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeRole = btn.dataset.role;
        draw();
      });
    });
  }

  draw();
}
