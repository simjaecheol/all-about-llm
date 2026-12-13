import { ALL_TOPICS } from '../../content/catalog.js';
import { GLOSSARY } from '../../content/glossary.js';
import { escapeHtml } from './shell.js';

export function createSearchModal() {
  const modal = document.getElementById('search-modal');
  const input = document.getElementById('search-input');
  const results = document.getElementById('search-results');

  function render(query) {
    const q = query.trim().toLowerCase();
    const matchedTopics = ALL_TOPICS.filter(({ track, topic }) => {
      if (!q) return true;
      const hay = `${track.title} ${topic.title} ${topic.subtitle || ''} ${(topic.keywords || []).join(' ')}`.toLowerCase();
      return hay.includes(q);
    }).slice(0, 12);

    const matchedGlossary = q
      ? GLOSSARY.filter((g) => `${g.term} ${g.def}`.toLowerCase().includes(q)).slice(0, 5)
      : [];

    let html = matchedTopics.map(({ track, topic }) => `
      <a class="search-item" href="#/${track.id}/${topic.id}">
        <div>
          <b>${escapeHtml(topic.title)}</b>
          <small>${escapeHtml(track.num)}. ${escapeHtml(track.title)} · ${escapeHtml(topic.subtitle || '')}</small>
        </div>
        <span class="${topic.mode === 'simulator' ? 'badge-sim' : 'badge-flow'}">
          ${topic.mode === 'simulator' ? '⚡ 시뮬레이터' : '▶ Flow'}
        </span>
      </a>
    `).join('');

    if (matchedGlossary.length) {
      html += `<div class="eyebrow" style="padding:10px 8px 4px;">GLOSSARY MATCHES</div>`;
      html += matchedGlossary.map((g) => `
        <div class="glossary-item">
          <b>${escapeHtml(g.term)}</b>
          <p>${escapeHtml(g.def)}</p>
        </div>
      `).join('');
    }

    if (!html) {
      html = `<div style="padding:24px;text-align:center;color:var(--muted);font-size:13.5px;">일치하는 토픽이나 용어가 없습니다.</div>`;
    }
    results.innerHTML = html;
  }

  function open() {
    modal.hidden = false;
    input.value = '';
    render('');
    setTimeout(() => input.focus(), 10);
  }

  function close() {
    modal.hidden = true;
  }

  document.getElementById('btn-search').addEventListener('click', open);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });
  results.addEventListener('click', (e) => {
    if (e.target.closest('a')) close();
  });
  input.addEventListener('input', () => render(input.value));

  return { open, close, isOpen: () => !modal.hidden };
}
