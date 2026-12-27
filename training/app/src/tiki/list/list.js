// list.js -- The 'tiki/list element (see src/tiki/ui.eta): a plain table
// whose first wide column takes the room there is, so names are not cut off.
//
// Props: title; columns, a list of [label, "left" | "right" | "wide" | "half" | "icon"];
// rows, a list of lists of text (an icon's is "folder" or "file"); selected, a
// row's index or an array of them; delete-label, what a trash can does;
// max-height; on-select and on-delete, called with { index }.
const svg = (path) => `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8"
  stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
const ICONS = {
  folder: svg('<path d="M3 6a2 2 0 0 1 2-2h4l2 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'),
  file: svg('<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>'),
  trash: svg('<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>'),
};
const CSS = `
.ml { background: var(--surface-1); border: 1px solid transparent; border-radius: var(--radius-l); padding: 16px 16px 14px;
  box-sizing: border-box; max-height: 100%; overflow: auto; font-family: var(--font-ui); font-size: var(--fs-s); color: var(--text-primary); }
.ml.bare { border: 0; padding: 0; background: none; }
.ml-title { font-weight: 600; font-size: var(--fs-m); margin-bottom: 8px; }
.ml table { width: 100%; border-collapse: collapse; }
.ml th { text-align: left; font-weight: 500; color: var(--text-muted); padding: 5px 8px; white-space: nowrap; }
.ml td { padding: 6px 8px; border-top: 1px solid var(--border); white-space: nowrap; font-variant-numeric: tabular-nums; }
.ml .right { text-align: right; }
.ml .wide { width: 100%; min-width: 110px; white-space: normal; overflow-wrap: anywhere; }
.ml .half { width: 50%; min-width: 110px; white-space: normal; overflow-wrap: anywhere; }
.ml .icon { width: 16px; padding-right: 0; color: var(--text-muted); }
.ml .icon.folder { color: var(--accent); }
.ml svg { display: block; }
.ml-trash { font: inherit; font-size: var(--fs-xs); background: none; border: 1px solid transparent; border-radius: var(--radius-s);
  padding: 2px 4px; color: var(--text-muted); cursor: pointer; }
.ml-trash:hover, .ml-trash:focus-visible { color: var(--text-primary); border-color: var(--border); }
.ml-trash.sure { color: var(--surface-1); background: var(--critical); }
.ml tr.pick { cursor: pointer; }
.ml tr.pick:hover td { background: var(--accent-soft); }
.ml tr.pick:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.ml tr.on td { background: var(--accent-soft); }
`;

export default function mount(el, props, emit) {
  if (!document.getElementById('tiki-list-css')) {
    const style = document.createElement('style');
    style.id = 'tiki-list-css';
    style.textContent = CSS;
    document.head.append(style);
  }
  const root = document.createElement('div');
  el.append(root);

  // The first press on a trash can asks, the second deletes.
  const calm = (button) => {
    button.classList.remove('sure');
    button.innerHTML = ICONS.trash;
  };
  const trash = (button, index) => {
    if (button.classList.contains('sure')) {
      button.disabled = true;
      emit(props['on-delete'], { index });
      return;
    }
    button.classList.add('sure');
    button.textContent = 'Delete?';
    setTimeout(() => calm(button), 4000);
  };

  const choose = (ev) => {
    if (ev.target.closest('.ml-trash')) return;
    const row = ev.target.closest('tr.pick');
    if (!row || (ev.type === 'keydown' && ev.key !== 'Enter' && ev.key !== ' ')) return;
    ev.preventDefault();
    emit(props['on-select'], { index: Number(row.dataset.index) });
  };
  root.addEventListener('click', choose);
  root.addEventListener('keydown', choose);

  function draw(next) {
    props = next;
    root.className = props.title ? 'ml' : 'ml bare';
    root.style.maxHeight = props['max-height'] ? `${props['max-height']}px` : '';
    const table = document.createElement('table');
    const columns = props.columns ?? [];
    const add = (row, tag, text, i) => {
      const cell = document.createElement(tag);
      cell.className = columns[i]?.[1] ?? '';
      if (tag === 'td' && cell.className === 'icon') {
        cell.innerHTML = ICONS[text] ?? '';
        cell.classList.add(text);
        cell.title = text;
      } else cell.textContent = text ?? '';
      row.append(cell);
    };
    const head = table.createTHead().insertRow();
    columns.forEach(([label], i) => add(head, 'th', label, i));
    if (props['on-delete']) head.append(document.createElement('th'));
    const body = table.createTBody();
    (props.rows ?? []).forEach((cells, index) => {
      const row = body.insertRow();
      row.dataset.index = index;
      if (props['on-select']) {
        row.classList.add('pick');
        row.tabIndex = 0;
      }
      if (index === props.selected || props.selected?.includes?.(index)) row.classList.add('on');
      cells.forEach((c, i) => add(row, 'td', c, i));
      if (props['on-delete']) {
        const button = document.createElement('button');
        button.className = 'ml-trash';
        button.title = props['delete-label'] ?? 'Delete';
        button.setAttribute('aria-label', button.title);
        calm(button);
        button.addEventListener('click', () => trash(button, index));
        row.insertCell().append(button);
      }
    });
    root.replaceChildren(table);
    if (props.title) {
      const title = document.createElement('div');
      title.className = 'ml-title';
      title.textContent = props.title;
      root.prepend(title);
    }
  }

  draw(props);
  return { update: draw };
}
