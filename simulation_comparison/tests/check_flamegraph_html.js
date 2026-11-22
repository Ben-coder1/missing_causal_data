// Exercise the generated page with a minimal DOM; requires only Node builtins.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync(process.argv[2], 'utf8');
const script = source.split('<script>')[1].split('</script>')[0];

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attributes = {};
    this.listeners = {};
    this.style = {};
    this.value = '';
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, handler) { this.listeners[name] = handler; }
}

const elements = Object.fromEntries(['profile', 'chart', 'meta', 'details', 'reset']
  .map(name => [name, new Element(name)]));
const document = {
  getElementById(name) { assert.ok(elements[name]); return elements[name]; },
  createElement(name) { return new Element(name); },
  createElementNS(namespace, name) { return new Element(name); },
};
const context = vm.createContext({document});
vm.runInContext(script, context);
const profiles = vm.runInContext('profiles', context);
assert.equal(profiles.length, 6);
assert.equal(elements.profile.children.length, profiles.length);
const counts = [];
for (let index = 0; index < profiles.length; index++) {
  elements.profile.value = String(index);
  elements.profile.onchange();
  const svg = elements.chart.children[0];
  assert.equal(svg.tag, 'svg');
  assert.ok(svg.children.length > 1);
  for (const group of svg.children) {
    const rect = group.children.find(child => child.tag === 'rect');
    assert.ok(Number(rect.attributes.width) > 0);
    assert.ok(Number(rect.attributes.x) >= 0);
    assert.ok(Number(rect.attributes.x) + Number(rect.attributes.width) <= 1400.000001);
  }
  const fullView = elements.meta.textContent;
  assert.ok(fullView.includes(profiles[index].label));
  svg.children[1].listeners.mouseenter();
  assert.ok(elements.details.textContent.includes('of view'));
  svg.children[1].listeners.click();
  assert.notEqual(elements.meta.textContent, fullView);
  elements.reset.onclick();
  assert.equal(elements.meta.textContent, fullView);
  counts.push(svg.children.length);
}
const report = {profiles: profiles.length, frames_per_full_view: counts,
                selection: 'passed', hover: 'passed', zoom: 'passed', reset: 'passed', geometry: 'passed'};
const path = require('node:path');
fs.writeFileSync(path.join(path.dirname(process.argv[2]), 'flamegraph_checks.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report));
