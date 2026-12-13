import { GLOSSARY } from '../../content/glossary.js';
import { escapeHtml } from './shell.js';

export function createGlossaryModal() {
  const modal = document.getElementById('glossary-modal');
  const input = document.getElementById('glossary-input');
  const list = document.getElementById('glossary-list');

  function render(query) {
    const q = query.trim().toLowerCase();
    const items = GLOSSARY.filter((g) => !q || `${g.term} ${g.def}`.toLowerCase().includes(q));
    list.innerHTML = items.length
      ? items.map((g) => `
          <div class="glossary-item">
            <b>${escapeHtml(g.term)}</b>
            <p>${escapeHtml(g.def)}</p>
          </div>
        `).join('')
      : `<div style="padding:20px;text-align:center;color:var(--muted);font-size:13.5px;">검색 결과가 없습니다.</div>`;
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

  document.getElementById('btn-glossary').addEventListener('click', open);
  document.getElementById('btn-close-glossary').addEventListener('click', close);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });
  input.addEventListener('input', () => render(input.value));

  return { open, close, isOpen: () => !modal.hidden };
}
