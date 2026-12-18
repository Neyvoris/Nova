'use strict';
const pages = new Map(Array.from(document.querySelectorAll('section.view'), el => [el.id, el]));
const routes = Array.from(document.querySelectorAll('[data-page]'));
const draft = document.querySelector('#draft');
const count = document.querySelector('#draft-count');
const theme = document.querySelector('#theme');
const motion = document.querySelector('#motion');
const html = document.documentElement;
const key = 'nova.ui.preferences.v1';
function route() {
  const page = location.hash.slice(1);
  const name = pages.has(page) ? page : 'chat';
  pages.forEach((element, id) => { element.hidden = name !== id; });
  routes.forEach(element => {
    if (element.dataset.page === name) element.setAttribute('aria-current', 'page');
    else element.removeAttribute('aria-current');
  });
  document.querySelector('#crumb').textContent = pages.get(name).dataset.title;
}
function updateCount() {
  count.textContent = new Intl.NumberFormat('ru').format(Array.from(draft.value).length) + ' симв.';
}
function setPreferences(save) {
  html.dataset.theme = theme.value === 'light' ? 'light' : 'dark';
  html.dataset.motion = motion.checked ? 'on' : 'off';
  if (save) {
    try { localStorage.setItem(key, JSON.stringify({theme: html.dataset.theme, motion: motion.checked})); }
    catch { /* Storage is optional for file URLs. */ }
  }
}
try {
  const saved = JSON.parse(localStorage.getItem(key) || '{}');
  theme.value = saved?.theme === 'light' ? 'light' : 'dark';
  motion.checked = saved?.motion !== false;
} catch { /* Use defaults. */ }
setPreferences(false);
route();
updateCount();
window.addEventListener('hashchange', route);
draft.addEventListener('input', updateCount);
for (const el of document.querySelectorAll('[data-draft]')) {
  el.addEventListener('click', () => {
    if (draft.value.trim()) { draft.focus(); return; }
    draft.value = el.dataset.draft;
    updateCount();
    draft.focus();
  });
}
document.querySelector('#new-draft').addEventListener('click', () => {
  // Don't discard an existing draft silently.
  if (draft.value.length > 0 && !window.confirm('Очистить текущий черновик?')) return;
  draft.value = '';
  updateCount();
  location.hash = 'chat';
  route();
  draft.focus();
});
theme.addEventListener('change', () => setPreferences(true));
motion.addEventListener('change', () => setPreferences(true));
