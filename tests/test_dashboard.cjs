// Offline DOM/canvas smoke test with real evaluator JSON; no browser packages required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
class Element {
  constructor() { this.children = []; this.clientWidth = 500; this.hidden = true; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = [...items]; }
  addEventListener() {}
  getContext() { return new Proxy({}, {get: (_, key) => () => {}}); }
}
const elements = new Map();
const document = {
  getElementById(id) { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); },
  createElement() { return new Element(); }
};
const context = vm.createContext({document, window: {devicePixelRatio: 1, addEventListener() {}}});
const html = fs.readFileSync(path.join(root, 'quadcopter_kpi_dashboard.html'), 'utf8');
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
assert.throws(() => context.render({schema_version: 1}), /v1/);
const result = JSON.parse(fs.readFileSync(path.join(root, 'validation/pilot_randomized_eval.json'), 'utf8'));
context.render(result);
assert.equal(elements.get('dashboard').hidden, false);
assert.equal(elements.get('cards').children.length, 8);
assert.equal(elements.get('rows').children.length, result.n_episodes);
assert.equal(elements.get('cards').children[0].children[1].textContent, '100.0%');
// Reupload must replace previous content instead of duplicating tables or cards.
context.render(result);
assert.equal(elements.get('cards').children.length, 8);
assert.equal(elements.get('rows').children.length, result.n_episodes);
assert.ok(elements.get('details').textContent.includes('Hover:'));
console.log('Dashboard: v2 rendering, v1 rejection and reupload passed.');
