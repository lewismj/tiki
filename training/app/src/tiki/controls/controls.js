// controls.js -- The 'tiki/controls element (see src/tiki/ui.eta): a row of
// flat round buttons, each with its name beside it, as in the workbench. All
// are quiet but the one a page is for ("go"). One that takes something from
// someone ("ask") asks first: the first press turns it red and adds a question
// mark, the second does it. Escape, leaving it, or a few seconds put it back.
//
// Props:
//   label      what the row is for, for screen readers
//   buttons    [icon, name, key, tone] for each, from the left: an icon from
//              ICONS; a key that does the same, if any, shown when pointed
//              at; and "go", "ask", "sure" (red: it answers a question) or ""
//   on-press   called with { index }, which button it was
//   accept     if given, pressing opens the browser's file picker instead, for
//              files as ".epd,.pgn"
//   on-load    called with { name, text }, the file picked there
const CSS = `
.mc { display: flex; flex-wrap: wrap; gap: 6px 12px; }
.mc-key { display: inline-flex; align-items: center; gap: 10px; padding: 1px 8px 1px 0; border: 0;
  background: none; font: inherit; text-align: left; cursor: pointer; outline: none; }
.mc-cap { flex: none; display: flex; align-items: center; justify-content: center; width: 26px; height: 26px; box-sizing: border-box; border-radius: 50%;
  border: 1px solid var(--border-strong); background: var(--surface-raised); color: var(--text-secondary); pointer-events: none;
  transition: border-color var(--t-fast) var(--ease-out); }
.mc-name { font-size: var(--fs-s); line-height: 1.2; white-space: nowrap; color: var(--text-secondary); pointer-events: none; transition: color var(--t-fast) var(--ease-out); }
.mc-key.go .mc-cap { background: var(--signal, var(--accent)); border-color: var(--signal, var(--accent)); color: var(--signal-ink, var(--accent-ink)); }
.mc-key.go .mc-name { color: var(--text-primary); }
.mc-key.sure .mc-cap { background: var(--critical); border-color: var(--critical); color: var(--surface-1); }
.mc-key.sure .mc-name { color: var(--critical); }
.mc-key:hover .mc-cap { border-color: var(--text-secondary); }
.mc-key.go:hover .mc-cap { border-color: var(--signal, var(--accent)); }
.mc-key.sure:hover .mc-cap { border-color: var(--critical); }
/* A line around a filled one, a small gap away. */
.mc-key:is(.go, .sure) .mc-cap { position: relative; --tone: var(--signal, var(--accent)); }
.mc-key.sure .mc-cap { --tone: var(--critical); }
.mc-key:is(.go, .sure):hover:not(:focus-visible) .mc-cap::after { content: ''; position: absolute; inset: -7px; pointer-events: none;
  border: 1px solid var(--tone); border-radius: 50%; }
.mc-key:hover:not(.sure) .mc-name { color: var(--text-primary); }
.mc-key:focus-visible .mc-cap { outline: 2px solid var(--accent); outline-offset: 2px; }
.mc-key.go:focus-visible .mc-cap { outline-color: var(--signal, var(--accent)); }
.mc svg { width: 13px; height: 13px; fill: currentColor; }
.mc-problem { flex-basis: 100%; font-size: var(--fs-xs); color: var(--critical); }
.mc-problem:empty { display: none; }
@media (prefers-reduced-motion: reduce) { .mc-cap, .mc-name { transition: none; } }
`;

// Each is drawn in a square of 16.
const ICONS = {
  all: 'M7.5 2.5 9 4 6 7h8v2H6l3 3-1.5 1.5L2 8z',
  previous: 'M7.5 3 9 4.5 5.5 8 9 11.5 7.5 13l-5-5zM13 3l1.5 1.5L11 8l3.5 3.5L13 13 8 8z',
  next: 'M8.5 3 7 4.5 10.5 8 7 11.5 8.5 13l5-5zM3 3 1.5 4.5 5 8l-3.5 3.5L3 13l5-5z',
  download: 'M7 2h2v5h3l-4 4-4-4h3zM2 12.5h12V14H2z',
  start: 'M2 3h2v10H2zM14 3v10L5 8z',
  play: 'M4 2.5v11L13.5 8z',
  pause: 'M4 3h3v10H4zM9 3h3v10H9z',
  end: 'M12 3h2v10h-2zM2 3v10l9-5z',
  back: 'M10.5 2.5 12 4 8 8l4 4-1.5 1.5L5 8z',
  cpu: 'M4 4h8v8H4zM5.5 5.5v5h5v-5zM7 7h2v2H7zM6 1.5h1.2V4H6zM8.8 1.5H10V4H8.8zM6 12h1.2v2.5H6zM8.8 12H10v2.5H8.8zM1.5 6H4v1.2H1.5zM1.5 8.8H4V10H1.5zM12 6h2.5v1.2H12zM12 8.8h2.5V10H12z',
  folder: 'M1.5 3h5L8 5h6.5v8h-13z',
  clear: 'M4.5 3 8 6.5 11.5 3 13 4.5 9.5 8l3.5 3.5-1.5 1.5L8 9.5 4.5 13 3 11.5 6.5 8 3 4.5z',
  upload: 'M7 11V6H4l4-4 4 4H9v5zM2 12.5h12V14H2z',
  add: 'M7 2.5h2V7h4.5v2H9v4.5H7V9H2.5V7H7z',
  check: 'M6.5 12.5 2 8l1.5-1.5 3 3 6-6L14 5z',
  stop: 'M4 4h8v8H4z',
  up: 'M8 2.5 13.5 8 12 9.5l-3-3v7H7v-7l-3 3L2.5 8z',
  open: 'M8 2.5 13.5 8 8 13.5 6.5 12l3-3h-7V7h7l-3-3z',
  retry: 'M8 3a5 5 0 1 0 5 5h-2a3 3 0 1 1-3-3v2.5L12 4 8 .5z',
  lock: 'M5 7V5a3 3 0 0 1 6 0v2h1.5v6.5h-9V7zm1.5 0h3V5a1.5 1.5 0 0 0-3 0z',
  forward: 'M5.5 2.5 4 4l4 4-4 4 1.5 1.5L11 8z',
};

// The most a browser may send Eta, as for Eta's own file button.
const FILE_MAX = 1024 * 1024;

const ASKING_MS = 5000;

const SVG = 'http://www.w3.org/2000/svg';

export default function mount(el, props, emit) {
  if (!document.getElementById('tiki-controls-css')) {
    const style = document.createElement('style');
    style.id = 'tiki-controls-css';
    style.textContent = CSS;
    document.head.append(style);
  }
  const root = document.createElement('div');
  root.className = 'mc';
  root.setAttribute('role', 'group');
  el.append(root);

  // The browser's file picker, made when a row first asks for one.
  let input = null;
  let problem = null;
  const pick = () => {
    if (!input) {
      input = document.createElement('input');
      input.type = 'file';
      input.hidden = true;
      problem = document.createElement('span');
      problem.className = 'mc-problem';
      problem.setAttribute('role', 'alert');
      input.addEventListener('change', async () => {
        const file = input.files?.[0];
        input.value = '';
        if (!file) return;
        problem.textContent = file.size > FILE_MAX ? `${file.name} is larger than 1 MB` : '';
        if (file.size > FILE_MAX) return;
        try {
          emit(props['on-load'], { name: file.name, text: await file.text() });
        } catch {
          problem.textContent = `${file.name} could not be read`;
        }
      });
      root.append(input, problem);
    }
    input.accept = props.accept;
    input.click();
  };

  const calm = (view) => {
    if (!view.asking) return;
    clearTimeout(view.asking);
    view.asking = 0;
    draw(props);
  };

  const make = (index) => {
    const button = document.createElement('button');
    button.className = 'mc-key';
    button.setAttribute('type', 'button');
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(SVG, 'path');
    svg.append(path);
    const cap = document.createElement('span');
    cap.className = 'mc-cap';
    cap.append(svg);
    const name = document.createElement('span');
    name.className = 'mc-name';
    button.append(cap, name);
    const view = { button, path, name, asking: 0 };
    button.addEventListener('click', () => {
      if (props.accept) {
        pick();
        return;
      }
      if (props.buttons[index][3] === 'ask' && !view.asking) {
        view.asking = setTimeout(() => calm(view), ASKING_MS);
        draw(props);
        return;
      }
      calm(view);
      emit(props['on-press'], { index });
    });
    button.addEventListener('blur', () => calm(view));
    button.addEventListener('keydown', (ev) => ev.key === 'Escape' && calm(view));
    root.append(button);
    return view;
  };

  // A button changes in place, so that the one pressed keeps the focus.
  const views = [];
  const draw = (next) => {
    const before = props.buttons ?? [];
    props = next;
    root.setAttribute('aria-label', props.label ?? '');
    const buttons = props.buttons ?? [];
    while (views.length > buttons.length) {
      const view = views.pop();
      clearTimeout(view.asking);
      view.button.remove();
    }
    buttons.forEach(([icon, name, key, tone], i) => {
      const view = (views[i] ??= make(i));
      // Another button now, in the same place: what was asked is not its question.
      if (view.asking && (before[i]?.[1] !== name || tone !== 'ask')) {
        clearTimeout(view.asking);
        view.asking = 0;
      }
      view.button.className = `mc-key ${view.asking ? 'sure' : (tone ?? '')}`;
      view.path.setAttribute('d', ICONS[icon] ?? '');
      view.name.textContent = view.asking ? `${name}?` : name;
      view.button.setAttribute('title', key ? `${name} (${key})` : name);
    });
  };
  draw(props);
  return { update: draw, destroy: () => views.forEach((v) => clearTimeout(v.asking)) };
}
