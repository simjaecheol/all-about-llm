/**
 * Hash-based router (#/ and #/<track>/<topic>) for zero-404 GitHub Pages deployment.
 */
export function parseRoute(hash = window.location.hash) {
  const clean = (hash || '').replace(/^#\/?/, '').trim();
  if (!clean) {
    return { view: 'landing', trackId: null, topicId: null };
  }
  const parts = clean.split('/').filter(Boolean);
  if (parts.length >= 2) {
    return { view: 'topic', trackId: parts[0], topicId: parts[1] };
  }
  return { view: 'track', trackId: parts[0], topicId: null };
}

export function navigate(path) {
  const normalized = path.startsWith('#') ? path : `#/${path.replace(/^\/+/, '')}`;
  if (window.location.hash === normalized) {
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  } else {
    window.location.hash = normalized;
  }
}

export function startRouter(onChange) {
  const handle = () => onChange(parseRoute(window.location.hash));
  window.addEventListener('hashchange', handle);
  handle();
  return () => window.removeEventListener('hashchange', handle);
}
