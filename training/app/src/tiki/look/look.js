// look.js -- The 'tiki/look element (see src/tiki/ui.eta): draws nothing, and
// adjusts how Eta's own elements look in this app.
//
// Eta rings its filled buttons in blue when pointed at; here they keep their
// colour, with a line of it around them, a small gap away (the file picker's
// round button, fp-key, has its own). In Sumi, the ticks of a dial go from
// dull sand to vermilion, so that a high value stands out.
const CSS = `
.button.primary { position: relative; }
.button.primary:hover:not(:disabled) { border-color: var(--signal); }
.button.primary:hover:not(:disabled, :focus-visible, .fp-key)::after { content: ''; position: absolute; inset: -7px; pointer-events: none;
  border: 1px solid var(--signal); border-radius: 8px; }
.button.primary:focus-visible { outline-color: var(--signal); }
:root[data-look=sumi] .dial { --tick-low: #7f7058; --tick-high: #f4652c; }
:root[data-look=sumi][data-theme=light] .dial { --tick-low: #c4b08c; --tick-high: #b0330f; }
`;

export default function mount(el) {
  if (el.parentElement) el.parentElement.style.display = 'none';
  if (!document.getElementById('tiki-look-css')) {
    const style = document.createElement('style');
    style.id = 'tiki-look-css';
    style.textContent = CSS;
    document.head.append(style);
  }
  return {};
}
