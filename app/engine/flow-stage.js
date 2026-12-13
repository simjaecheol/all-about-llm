import { escapeHtml } from '../ui/shell.js';

const ACCENT_MAP = {
  cyan: 'var(--cyan)',
  indigo: 'var(--indigo)',
  emerald: 'var(--emerald)',
  amber: 'var(--amber)',
  rose: 'var(--rose)',
};

function computeEdgePath(fromNode, toNode, edge) {
  const fw = fromNode.w || 164;
  const fh = fromNode.h || 84;
  const tw = toNode.w || 164;
  const th = toNode.h || 84;

  const fcX = fromNode.x + fw / 2;
  const fcY = fromNode.y + fh / 2;
  const tcX = toNode.x + tw / 2;
  const tcY = toNode.y + th / 2;

  if (edge.path) return edge.path;

  const dx = tcX - fcX;
  const dy = tcY - fcY;

  if (edge.loop) {
    const bend = edge.bend ?? 90;
    const x1 = fcX;
    const y1 = fromNode.y + fh;
    const x2 = tcX;
    const y2 = toNode.y + th;
    const cy = Math.max(y1, y2) + bend;
    return `M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${y2}`;
  }

  let x1, y1, x2, y2;
  if (Math.abs(dx) >= Math.abs(dy)) {
    if (dx >= 0) {
      x1 = fromNode.x + fw;
      y1 = fcY;
      x2 = toNode.x;
      y2 = tcY;
    } else {
      x1 = fromNode.x;
      y1 = fcY;
      x2 = toNode.x + tw;
      y2 = tcY;
    }
    const mx = (x1 + x2) / 2;
    return `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
  } else {
    if (dy >= 0) {
      x1 = fcX;
      y1 = fromNode.y + fh;
      x2 = tcX;
      y2 = toNode.y;
    } else {
      x1 = fcX;
      y1 = fromNode.y;
      x2 = tcX;
      y2 = toNode.y + th;
    }
    const my = (y1 + y2) / 2;
    return `M ${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2}`;
  }
}

export function mountFlowStage(container, { track, topic, adj }) {
  const flow = topic.flow;
  const steps = flow.steps || [];
  const nodes = flow.nodes || [];
  const edges = flow.edges || [];
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const viewBox = flow.viewBox || '0 0 960 400';

  let cur = 0;
  let playing = false;
  let speedIdx = 0;
  const speeds = [
    { label: '1.0x', ms: 2200 },
    { label: '1.5x', ms: 1450 },
    { label: '0.7x', ms: 3100 },
  ];
  let timer = null;

  container.innerHTML = `
    <div class="topic-stage-page">
      <div class="floating-caption" id="flow-caption">
        <div class="cap-step" id="cap-step"></div>
        <div class="cap-title" id="cap-title"></div>
        <div class="cap-desc" id="cap-desc"></div>
      </div>
      <div class="mode-badge-top">
        <span style="color:var(--indigo)">▶ Flow 애니메이션</span>
        <span>·</span>
        <span>노드 클릭 또는 ←/→ 키로 탐색</span>
      </div>
      <div class="stage-container">
        <svg class="flow-svg" id="flow-svg" viewBox="${escapeHtml(viewBox)}" role="img" aria-label="${escapeHtml(topic.title)} 흐름 다이어그램"></svg>
      </div>
    </div>
  `;

  const dock = document.createElement('div');
  dock.className = 'presentation-dock';
  dock.innerHTML = `
    ${adj.prev ? `<a class="dock-nav-link" href="#/${adj.prev.track.id}/${adj.prev.topic.id}" title="이전 토픽">‹ ${escapeHtml(adj.prev.topic.title)}</a><span class="dock-sep"></span>` : ''}
    <button class="dock-btn" id="dock-prev">◀ 이전</button>
    <button class="dock-btn primary" id="dock-play">▶ 재생</button>
    <button class="dock-btn" id="dock-next">다음 ▶</button>
    <div class="dock-dots" id="dock-dots"></div>
    <button class="dock-btn" id="dock-speed" title="재생 속도">${speeds[0].label}</button>
    ${adj.next ? `<span class="dock-sep"></span><a class="dock-nav-link" href="#/${adj.next.track.id}/${adj.next.topic.id}" title="다음 토픽">${escapeHtml(adj.next.topic.title)} ›</a>` : ''}
  `;
  document.body.appendChild(dock);

  const svg = container.querySelector('#flow-svg');
  const capStep = container.querySelector('#cap-step');
  const capTitle = container.querySelector('#cap-title');
  const capDesc = container.querySelector('#cap-desc');
  const dotsWrap = dock.querySelector('#dock-dots');
  const playBtn = dock.querySelector('#dock-play');
  const speedBtn = dock.querySelector('#dock-speed');

  function render() {
    const step = steps[cur] || { title: topic.title, desc: topic.subtitle || '', activeNodes: [], activeEdges: [] };
    const activeNodes = new Set(step.activeNodes || []);
    const activeEdges = new Set(step.activeEdges || []);
    const doneNodes = new Set();
    for (let i = 0; i < cur; i++) {
      (steps[i].activeNodes || []).forEach((id) => {
        if (!activeNodes.has(id)) doneNodes.add(id);
      });
    }

    capStep.textContent = `STEP ${cur + 1} / ${steps.length} · ${track.num} ${track.shortTitle || track.title}`;
    capTitle.textContent = step.title;
    capDesc.textContent = step.desc;

    let svgMarkup = `
      <defs>
        <marker id="arr-idle" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--node-stroke)" />
        </marker>
        <marker id="arr-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--cyan)" />
        </marker>
        <marker id="arr-loop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--amber)" />
        </marker>
      </defs>
    `;

    // Render edges first
    edges.forEach((edge, idx) => {
      const from = nodeMap.get(edge.from);
      const to = nodeMap.get(edge.to);
      if (!from || !to) return;
      const eid = edge.id || `${edge.from}->${edge.to}`;
      const isActive = activeEdges.has(eid);
      const d = computeEdgePath(from, to, edge);
      const cls = `flow-edge ${edge.loop ? 'loop' : ''} ${isActive ? 'active' : ''}`;
      const marker = isActive ? (edge.loop ? 'url(#arr-loop)' : 'url(#arr-active)') : 'url(#arr-idle)';
      const pathId = `epath-${idx}`;

      svgMarkup += `<path id="${pathId}" class="${cls}" d="${d}" marker-end="${marker}" />`;

      if (isActive) {
        const dotColor = edge.loop ? 'var(--amber)' : 'var(--cyan)';
        svgMarkup += `
          <circle r="4.5" fill="${dotColor}">
            <animateMotion dur="1.15s" repeatCount="indefinite">
              <mpath href="#${pathId}" />
            </animateMotion>
          </circle>
        `;
      }

      if (edge.label) {
        const lx = edge.lx ?? ((from.x + (from.w || 164) / 2 + to.x + (to.w || 164) / 2) / 2);
        const ly = edge.ly ?? ((from.y + (from.h || 84) / 2 + to.y + (to.h || 84) / 2) / 2 + (edge.loop ? (edge.bend ?? 90) + 18 : -10));
        svgMarkup += `<text class="flow-edge-label ${isActive ? 'active' : ''}" x="${lx}" y="${ly}" text-anchor="middle">${escapeHtml(edge.label)}</text>`;
      }
    });

    // Render nodes
    nodes.forEach((n) => {
      const w = n.w || 164;
      const h = n.h || 84;
      const cx = n.x + w / 2;
      const isActive = activeNodes.has(n.id);
      const isDone = doneNodes.has(n.id);
      const cls = `flow-node ${isActive ? 'active' : ''} ${isDone ? 'done' : ''}`;
      const tagColor = ACCENT_MAP[n.accent] || 'var(--cyan)';

      svgMarkup += `
        <g class="${cls}" data-node="${escapeHtml(n.id)}">
          <rect class="flow-node-rect" x="${n.x}" y="${n.y}" width="${w}" height="${h}" rx="14" />
          <text class="flow-node-tag" x="${cx}" y="${n.y + 26}" text-anchor="middle" style="fill:${tagColor}">${escapeHtml(n.tag || '')}</text>
          <text class="flow-node-title" x="${cx}" y="${n.y + 49}" text-anchor="middle">${escapeHtml(n.title)}</text>
          ${n.sub ? `<text class="flow-node-sub" x="${cx}" y="${n.y + 68}" text-anchor="middle">${escapeHtml(n.sub)}</text>` : ''}
        </g>
      `;
    });

    svg.innerHTML = svgMarkup;

    svg.querySelectorAll('.flow-node').forEach((g) => {
      g.addEventListener('click', () => {
        const nid = g.dataset.node;
        const foundIdx = steps.findIndex((s) => (s.activeNodes || []).includes(nid));
        if (foundIdx >= 0) {
          stop();
          cur = foundIdx;
          render();
        }
      });
    });

    dotsWrap.innerHTML = steps
      .map((_, i) => `<div class="dock-dot ${i === cur ? 'active' : ''}" data-idx="${i}" title="Step ${i + 1}"></div>`)
      .join('');
    dotsWrap.querySelectorAll('.dock-dot').forEach((dot) => {
      dot.addEventListener('click', () => {
        stop();
        cur = Number(dot.dataset.idx);
        render();
      });
    });
  }

  function next() {
    cur = (cur + 1) % steps.length;
    render();
  }

  function prev() {
    cur = (cur - 1 + steps.length) % steps.length;
    render();
  }

  function stop() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    playing = false;
    playBtn.textContent = '▶ 재생';
  }

  function start() {
    stop();
    playing = true;
    playBtn.textContent = '⏸ 일시정지';
    timer = setInterval(next, speeds[speedIdx].ms);
  }

  function togglePlay() {
    if (playing) stop();
    else start();
  }

  dock.querySelector('#dock-prev').addEventListener('click', () => { stop(); prev(); });
  dock.querySelector('#dock-next').addEventListener('click', () => { stop(); next(); });
  playBtn.addEventListener('click', togglePlay);
  speedBtn.addEventListener('click', () => {
    speedIdx = (speedIdx + 1) % speeds.length;
    speedBtn.textContent = speeds[speedIdx].label;
    if (playing) start();
  });

  render();

  return {
    next,
    prev,
    togglePlay,
    unmount() {
      stop();
      dock.remove();
    },
  };
}
