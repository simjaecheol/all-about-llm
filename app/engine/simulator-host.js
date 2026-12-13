import { SIMULATORS } from '../../content/simulators/index.js';
import { escapeHtml } from '../ui/shell.js';

export function mountSimulatorHost(container, { track, topic, adj }) {
  container.innerHTML = `
    <div class="topic-stage-page">
      <div class="mode-badge-top">
        <span style="color:var(--cyan)">⚡ 인터랙티브 시뮬레이터</span>
        <span>·</span>
        <span>직접 조작해 원리를 체험하세요</span>
      </div>
      <div class="stage-container" id="sim-mount"></div>
    </div>
  `;

  const dock = document.createElement('div');
  dock.className = 'presentation-dock';
  dock.innerHTML = `
    ${adj.prev ? `<a class="dock-nav-link" href="#/${adj.prev.track.id}/${adj.prev.topic.id}">‹ ${escapeHtml(adj.prev.topic.title)}</a><span class="dock-sep"></span>` : ''}
    <span style="font-size:12px;color:var(--muted);padding:0 6px;">${escapeHtml(track.num)}. ${escapeHtml(topic.title)}</span>
    <button class="dock-btn" id="dock-explain">◫ 해설 보기 (D)</button>
    ${adj.next ? `<span class="dock-sep"></span><a class="dock-nav-link" href="#/${adj.next.track.id}/${adj.next.topic.id}">${escapeHtml(adj.next.topic.title)} ›</a>` : ''}
  `;
  document.body.appendChild(dock);

  dock.querySelector('#dock-explain').addEventListener('click', () => {
    document.getElementById('btn-drawer')?.click();
  });

  const mountEl = container.querySelector('#sim-mount');
  const factory = SIMULATORS[topic.simulatorId];
  let simInstance = null;

  try {
    if (!factory) {
      throw new Error(`시뮬레이터 '${topic.simulatorId}'를 찾을 수 없습니다.`);
    }
    simInstance = factory(mountEl, topic);
  } catch (err) {
    console.error('[SimulatorHost]', err);
    mountEl.innerHTML = `
      <div class="sim-card" style="text-align:center;">
        <h2>시뮬레이터 로드 오류</h2>
        <p style="color:var(--rose);font-size:13.5px;">${escapeHtml(err.message)}</p>
      </div>
    `;
  }

  return {
    unmount() {
      if (simInstance && typeof simInstance.unmount === 'function') {
        simInstance.unmount();
      }
      dock.remove();
    },
  };
}
