// Optional DOM smoke test: install jsdom in a disposable directory, then set
// NODE_PATH to its node_modules. No browser, network or local file URL is used.
// node scripts/test_execution_viewer_dom.cjs GENERATED_ARTIFACT_DIRECTORY
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM, VirtualConsole } = require('jsdom');
const root = process.argv[2];
assert(root, 'pass the generated execution-viewer artifact directory');
let count = 0;
for (const name of ['cpu-aggregate', 'metal-aggregate', 'metal-projection', 'metal-cpu-only', 'metal-truncated', 'metal-disabled']) {
  const data = JSON.parse(fs.readFileSync(path.join(root, name+'.json'), 'utf8'));
  const errors=[];
  const log=new VirtualConsole();
  log.on('jsdomError', error=>errors.push(error));
  const dom = new JSDOM(fs.readFileSync(path.join(root, name+'.html'), 'utf8'),
    {runScripts:'dangerously', virtualConsole:log});
  const d = dom.window.document;
  assert.equal(d.querySelector('#sql').textContent,data.sql);
  assert.equal(d.querySelectorAll('button.node').length,data.nodes.length);
  assert.equal(d.querySelector('#fragment-view').hidden,data.fragments.length===0);
  if(data.fragments.length) {
    const fragment=data.fragments[0], capture=fragment.captures[0];
    if (capture) {
    const select=d.querySelector('#request');
    assert.equal(select.options.length,capture.requests.length);
    for (let i=0;i<capture.requests.length;i++) {
      select.value=String(i);select.dispatchEvent(new dom.window.Event('change'));
      assert.equal(d.querySelectorAll('svg .stage').length,capture.requests[i].stages.length);
      assert.equal(d.querySelectorAll('svg .edge').length,capture.requests[i].stages.reduce((n,s)=>n+s.dependencies.length,0));
    }
    assert(d.querySelector('#request-summary').textContent.includes(`Capture dropped: ${capture.dropped}`));
    } else {
      assert.equal(d.querySelectorAll('svg .stage').length,0);
      assert(d.querySelector('#request-summary').textContent.includes('No request captures'));
    }
    d.querySelector('button[data-node="root"]').click();
    assert(d.querySelector('#fragment-view').hidden);
    d.querySelector(`button[data-node="${fragment.node_id}"]`).click();
    assert(!d.querySelector('#fragment-view').hidden);
    assert.equal(d.querySelector('#source-plan').textContent,fragment.source_plan);
  }
  for(const detail of d.querySelectorAll('details')){detail.open=true;assert(detail.open);}
  assert.deepEqual(errors,[]);
  dom.window.close();count++;
}
console.log(`${count} real snapshots: inline JS, plan selection, request changes, DAG edges and source panes passed`);
