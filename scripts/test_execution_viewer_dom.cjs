"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const { JSDOM, VirtualConsole } = require("jsdom");

function openPage(path) {
  const errors = [];
  const dom = new JSDOM(fs.readFileSync(path, "utf8"), {
    runScripts: "dangerously",
    pretendToBeVisual: true,
    virtualConsole: new VirtualConsole()
      .on("jsdomError", (error) => errors.push(error.message)),
  });
  assert.deepEqual(errors, [], `script errors while loading ${path}`);
  return { dom, document: dom.window.document, errors };
}

function selectedStage(document) {
  return document.querySelector(".stage.selected");
}

function clickSvg(element, window) {
  element.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
}

function testStageInspectorAndZoom(path) {
  const { dom, document } = openPage(path);
  assert.equal(document.querySelectorAll(".node").length, 2);
  assert.equal(document.querySelectorAll(".stage").length, 3);
  assert.equal(selectedStage(document).dataset.stageId, "4");
  assert.equal(document.getElementById("stage-kind").textContent, "Upload");
  assert.equal(document.getElementById("stage-class").textContent, "Boundary; no kernel launch");
  assert.equal(document.getElementById("stage-dependencies").textContent, "None");
  assert.equal(document.getElementById("stage-dependents").textContent, "8");

  clickSvg(document.querySelector('[data-stage-id="8"]'), dom.window);
  assert.equal(document.getElementById("stage-kind").textContent, "FusedAggregatePartial");
  assert.equal(document.getElementById("stage-class").textContent, "Kernel stage");
  assert.equal(document.getElementById("stage-dependencies").textContent, "4");
  assert.equal(document.getElementById("stage-dependents").textContent, "9");

  const materialize = document.querySelector('[data-stage-id="9"]');
  materialize.dispatchEvent(new dom.window.KeyboardEvent("keydown", {
    key: "Enter", bubbles: true, cancelable: true,
  }));
  assert.equal(document.getElementById("stage-kind").textContent, "Materialize");
  assert.equal(document.getElementById("stage-class").textContent, "Boundary; no kernel launch");
  assert.equal(document.getElementById("stage-dependencies").textContent, "8");
  assert.equal(document.getElementById("stage-dependents").textContent, "None");

  const svg = document.querySelector("#dag-viewport svg");
  const initialWidth = Number.parseFloat(svg.style.width);
  document.getElementById("zoom-in").click();
  assert.ok(Number.parseFloat(svg.style.width) > initialWidth);
  assert.match(document.getElementById("zoom-level").textContent, /%$/);
  document.getElementById("zoom-out").click();
  assert.ok(Math.abs(Number.parseFloat(svg.style.width) - initialWidth) < 1);
  document.getElementById("fit-graph").click();
  assert.match(document.getElementById("zoom-level").textContent, /^Fit/);
  dom.window.close();
}

function testPartitionRequestResetAndOmittedOnly(path, omittedPath) {
  const { dom, document } = openPage(path);
  const requestSelect = document.getElementById("request");
  assert.equal(requestSelect.options.length, 2);
  clickSvg(document.querySelector('[data-stage-id="8"]'), dom.window);
  requestSelect.value = "1";
  requestSelect.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  assert.equal(selectedStage(document).dataset.stageId, "4", "request change resets selected stage");
  assert.equal(document.getElementById("omission-notice").textContent,
    "1 request(s) omitted by the capture limit.");

  const partitionSelect = document.getElementById("partition");
  partitionSelect.value = "1";
  partitionSelect.dispatchEvent(new dom.window.Event("change", { bubbles: true }));
  assert.equal(requestSelect.options.length, 1);
  assert.equal(selectedStage(document).dataset.stageId, "4", "partition change resets stage");
  assert.equal(document.getElementById("omission-notice").textContent,
    "2 request(s) omitted by the capture limit.");
  dom.window.close();

  const omittedPage = openPage(omittedPath);
  const omittedDocument = omittedPage.document;
  assert.equal(omittedDocument.getElementById("wall").textContent, "Not timed");
  assert.equal(omittedDocument.getElementById("omission-notice").hidden, false);
  assert.match(omittedDocument.getElementById("omission-notice").textContent, /3 request\(s\) omitted/);
  assert.match(omittedDocument.getElementById("request-summary").textContent,
    /No requests retained.*3 omitted/);
  const select = omittedDocument.getElementById("partition");
  select.value = "1";
  select.dispatchEvent(new omittedPage.dom.window.Event("change", { bubbles: true }));
  assert.match(omittedDocument.getElementById("request-summary").textContent,
    /No requests were captured in this partition/);
  assert.equal(omittedDocument.getElementById("omission-notice").hidden, true);
  assert.equal(omittedDocument.getElementById("zoom-in").disabled, true);
  assert.equal(omittedDocument.getElementById("zoom-level").textContent, "—");
  omittedPage.dom.window.close();
}

function testMaximumStageDepth(path) {
  const { dom, document } = openPage(path);
  assert.equal(document.querySelectorAll(".stage").length, 4096);
  assert.equal(document.querySelectorAll(".edge").length, 4095);
  const svg = document.querySelector("#dag-viewport svg");
  assert.ok(Number.parseFloat(svg.style.width) <= 901, "Fit uses the full graph width without a false minimum scale");
  assert.ok(Number.parseFloat(svg.style.height) <= 401);
  document.getElementById("actual-size").click();
  assert.equal(Number.parseFloat(svg.style.width), Number(svg.getAttribute("viewBox").split(" ")[2]));
  const last = document.querySelector('[data-stage-id="4095"]');
  last.dispatchEvent(new dom.window.KeyboardEvent("keydown", {
    key: " ", bubbles: true, cancelable: true,
  }));
  assert.equal(document.getElementById("stage-kind").textContent, "Materialize");
  assert.equal(document.getElementById("stage-class").textContent, "Boundary; no kernel launch");
  assert.equal(document.getElementById("stage-dependencies").textContent, "4094");
  assert.equal(document.getElementById("stage-dependents").textContent, "None");
  assert.equal(document.querySelector("#dag-viewport svg").dataset.zoom.length > 0, true);
  dom.window.close();
}

function testRealSnapshots(directory) {
  const path = require("node:path");
  const names = ["cpu-aggregate", "metal-aggregate", "metal-projection", "metal-cpu-only", "metal-truncated", "metal-disabled"];
  for (const name of names) {
    const capture = JSON.parse(fs.readFileSync(path.join(directory, name + ".json"), "utf8"));
    const { dom, document } = openPage(path.join(directory, name + ".html"));
    assert.equal(document.querySelector("#sql").textContent, capture.sql);
    assert.equal(document.querySelectorAll("button.node").length, capture.nodes.length);
    for (const node of capture.nodes) {
      document.querySelector(`button[data-node="${node.id}"]`).click();
      const fragment = capture.fragments.find((f) => f.node_id === node.id);
      assert.equal(document.querySelector("#fragment-view").hidden, !fragment);
      if (!fragment) continue;
      assert.equal(document.querySelector("#source-plan").textContent, fragment.source_plan);
      for (let p = 0; p < fragment.captures.length; p++) {
        const partition = document.querySelector("#partition");
        partition.value = String(p);
        partition.dispatchEvent(new dom.window.Event("change"));
        const c = fragment.captures[p];
        assert.equal(document.querySelector("#request").options.length, c.requests.length);
        for (let r = 0; r < c.requests.length; r++) {
          const request = document.querySelector("#request");
          request.value = String(r);
          request.dispatchEvent(new dom.window.Event("change"));
          assert.equal(document.querySelectorAll(".stage").length, c.requests[r].stages.length);
          assert.equal(document.querySelectorAll(".edge").length, c.requests[r].stages.reduce((n,s) => n+s.dependencies.length, 0));
          const last = c.requests[r].stages.at(-1);
          if (last) {
            clickSvg(document.querySelector(`[data-stage-id="${last.id}"]`), dom.window);
            assert.equal(document.querySelector("#stage-kind").textContent, last.kind);
          }
        }
      }
    }
    dom.window.close();
  }
  console.log("6 real snapshots: node, partition, request and stage interactions passed");
}

if (process.argv[2] === "--real") {
  assert(process.argv[3], "pass the real snapshot directory");
  testRealSnapshots(process.argv[3]);
} else {
  const [interactivePath, omittedPath, longPath] = process.argv.slice(2);
  assert.ok(interactivePath && omittedPath && longPath, "expected paths to three generated HTML fixtures");
  testStageInspectorAndZoom(interactivePath);
  testPartitionRequestResetAndOmittedOnly(interactivePath, omittedPath);
  testMaximumStageDepth(longPath);
  process.stdout.write("DOM execution viewer checks passed\n");
}
