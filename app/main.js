import { startRouter, navigate } from './router.js';
import { createShell } from './ui/shell.js';
import { renderLanding } from './ui/landing.js';
import { createSearchModal } from './ui/search-modal.js';
import { createGlossaryModal } from './ui/glossary-modal.js';
import { mountFlowStage } from './engine/flow-stage.js';
import { mountSimulatorHost } from './engine/simulator-host.js';
import { TRACKS, getTopicContext, getAdjacentTopics } from '../content/catalog.js';

const viewRoot = document.getElementById('view-root');
const shell = createShell();
const searchModal = createSearchModal();
const glossaryModal = createGlossaryModal();

let activeController = null;

function cleanupActive() {
  if (activeController && typeof activeController.unmount === 'function') {
    activeController.unmount();
  }
  activeController = null;
  const oldDock = document.querySelector('.presentation-dock');
  if (oldDock) oldDock.remove();
}

function renderRoute(route) {
  cleanupActive();
  viewRoot.scrollTop = 0;

  if (route.view === 'landing') {
    shell.setTopicContext(null, null);
    document.title = 'All About LLM — Interactive Visual Guide';
    renderLanding(viewRoot);
    return;
  }

  if (route.view === 'track') {
    const tr = TRACKS.find((t) => t.id === route.trackId);
    if (tr && tr.topics.length) {
      navigate(`#/${tr.id}/${tr.topics[0].id}`);
      return;
    }
    navigate('#/');
    return;
  }

  const ctx = getTopicContext(route.trackId, route.topicId);
  if (!ctx) {
    navigate('#/');
    return;
  }

  const { track, topic } = ctx;
  const adj = getAdjacentTopics(track.id, topic.id);
  shell.setTopicContext(track, topic);
  document.title = `${topic.title} — All About LLM`;

  if (topic.mode === 'simulator') {
    activeController = mountSimulatorHost(viewRoot, { track, topic, adj });
  } else {
    activeController = mountFlowStage(viewRoot, { track, topic, adj });
  }
}

window.addEventListener('keydown', (e) => {
  const tag = (e.target?.tagName || '').toLowerCase();
  const isTyping = tag === 'input' || tag === 'textarea' || tag === 'select';

  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    glossaryModal.close();
    searchModal.open();
    return;
  }

  if (e.key === 'Escape') {
    searchModal.close();
    glossaryModal.close();
    shell.closeAll();
    return;
  }

  if (isTyping || searchModal.isOpen() || glossaryModal.isOpen()) return;

  if (e.key === '/') {
    e.preventDefault();
    searchModal.open();
  } else if (e.key.toLowerCase() === 'g') {
    glossaryModal.open();
  } else if (e.key.toLowerCase() === 'm') {
    shell.toggleMenu();
  } else if (e.key.toLowerCase() === 'd') {
    shell.toggleExplain();
  } else if (e.key === 'ArrowRight' && activeController?.next) {
    activeController.next();
  } else if (e.key === 'ArrowLeft' && activeController?.prev) {
    activeController.prev();
  } else if (e.key === ' ' && activeController?.togglePlay) {
    e.preventDefault();
    activeController.togglePlay();
  }
});

startRouter(renderRoute);
