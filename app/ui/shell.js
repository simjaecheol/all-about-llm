import { TRACKS, getTopicById } from '../../content/catalog.js';

export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function createShell() {
  const navDrawer = document.getElementById('nav-drawer');
  const navBody = document.getElementById('nav-drawer-body');
  const backdrop = document.getElementById('menu-backdrop');
  const explainDrawer = document.getElementById('explain-drawer');
  const explainBtn = document.getElementById('btn-drawer');
  const explainEyebrow = document.getElementById('explain-eyebrow');
  const explainTitle = document.getElementById('explain-title');
  const explainBody = document.getElementById('explain-body');
  const breadcrumb = document.getElementById('breadcrumb');
  const themeBtn = document.getElementById('btn-theme');

  let menuOpen = false;
  let explainOpen = false;

  function renderNav(activeKey = '') {
    navBody.innerHTML = TRACKS.map((track) => `
      <div class="nav-track-group">
        <h4>${escapeHtml(track.num)}. ${escapeHtml(track.title)}</h4>
        ${track.topics.map((t) => {
          const key = `${track.id}/${t.id}`;
          const cls = key === activeKey ? 'active' : '';
          const badge = t.mode === 'simulator' ? '⚡' : '▶';
          return `<a href="#/${key}" class="${cls}">
            <span>${escapeHtml(t.title)}</span>
            <span style="opacity:.7;font-size:11px">${badge}</span>
          </a>`;
        }).join('')}
      </div>
    `).join('');
  }

  function setMenu(open) {
    menuOpen = open;
    navDrawer.classList.toggle('open', open);
    backdrop.hidden = !open;
  }

  function setExplain(open) {
    explainOpen = open;
    explainDrawer.classList.toggle('open', open);
    explainBtn.classList.toggle('active', open);
  }

  function setTopicContext(track, topic) {
    if (!track || !topic) {
      breadcrumb.innerHTML = '';
      explainBtn.hidden = true;
      setExplain(false);
      renderNav('');
      return;
    }

    breadcrumb.innerHTML = `<span>${escapeHtml(track.num)}. ${escapeHtml(track.title)}</span><span>/</span><b>${escapeHtml(topic.title)}</b>`;
    explainBtn.hidden = false;
    renderNav(`${track.id}/${topic.id}`);

    const d = topic.drawer || {};
    explainEyebrow.textContent = `${track.num}. ${track.title}`;
    explainTitle.textContent = topic.title;

    let html = '';
    if (d.summary) {
      html += `<div class="explain-section"><h4>핵심 원리</h4><p class="explain-summary">${escapeHtml(d.summary)}</p></div>`;
    }
    if (d.points?.length) {
      html += `<div class="explain-section"><h4>주요 메커니즘</h4><ul class="explain-points">
        ${d.points.map((p) => `<li><b>${escapeHtml(p.label)}</b> — ${escapeHtml(p.text)}</li>`).join('')}
      </ul></div>`;
    }
    if (d.table?.headers?.length) {
      html += `<div class="explain-section"><h4>${escapeHtml(d.table.title || '비교 요약')}</h4>
        <table class="explain-table">
          <thead><tr>${d.table.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
          <tbody>${d.table.rows.map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c)}</td>`).join('')}</tr>`).join('')}</tbody>
        </table></div>`;
    }
    if (d.tip) {
      html += `<div class="explain-section"><h4>실무 포인트</h4><div class="explain-tip">${escapeHtml(d.tip)}</div></div>`;
    }
    if (d.related?.length) {
      const links = d.related
        .map((ref) => {
          const found = getTopicById(ref);
          return found ? `<a href="#/${found.track.id}/${found.topic.id}">→ ${escapeHtml(found.topic.title)}</a>` : '';
        })
        .filter(Boolean)
        .join('');
      if (links) {
        html += `<div class="explain-section"><h4>연관 토픽</h4><div class="related-links">${links}</div></div>`;
      }
    }
    explainBody.innerHTML = html;
  }

  function initTheme() {
    const saved = localStorage.getItem('all-about-llm-theme') || 'dark';
    applyTheme(saved);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    themeBtn.textContent = theme === 'dark' ? '☾' : '☀';
    localStorage.setItem('all-about-llm-theme', theme);
  }

  document.getElementById('btn-menu').addEventListener('click', () => setMenu(!menuOpen));
  document.getElementById('btn-close-menu').addEventListener('click', () => setMenu(false));
  backdrop.addEventListener('click', () => setMenu(false));
  navBody.addEventListener('click', (e) => {
    if (e.target.closest('a')) setMenu(false);
  });

  explainBtn.addEventListener('click', () => setExplain(!explainOpen));
  document.getElementById('btn-close-drawer').addEventListener('click', () => setExplain(false));
  explainBody.addEventListener('click', (e) => {
    if (e.target.closest('a')) setExplain(false);
  });

  themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });

  initTheme();
  renderNav('');

  return {
    setTopicContext,
    toggleMenu: () => setMenu(!menuOpen),
    toggleExplain: () => { if (!explainBtn.hidden) setExplain(!explainOpen); },
    closeAll: () => { setMenu(false); setExplain(false); },
  };
}
