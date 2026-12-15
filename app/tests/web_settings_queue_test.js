"use strict";
// Run with: node --test app/tests/web_settings_queue_test.js. No browser, network or GPU.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

// Use the actual settings controls and actions. Replace only browser startup, not the queue under test.
const file = path.join(__dirname, "../web/app.js");
const source = fs.readFileSync(file, "utf8").replace("\nbuild();", `
  api = request;
  h = element;
  icon = openSheet = closeSheet = toast = () => {};
  ui.settings = buildSettings();
  Object.assign(hooks, {act, flush: ui.settings.flush, openNames});
  return;
`);

function browser(post) {
  const calls = [], hooks = {};
  function element(tag, props, ...children) {
    const el = {append() {}, ...props};
    if (el.class === "target") hooks.language = el;
    if (tag === "input" && el.type === "text") hooks.about = el;
    if (tag === "button" && children.includes("Save and translate again")) hooks.again = props.onclick;
    return el;
  }
  async function request(method, url, data) {
    if (method === "GET") return {names: [{name: "A", english: "B", lines: []}], own: true, file: "g", job: "job-en"};
    calls.push(data ? [url, {...data}] : [url]);
    if (post) await post(url);
  }
  // Fire saves explicitly, so a slow machine cannot change the interleaving.
  vm.runInNewContext(source, {hooks, request, element, history: {}, window: {addEventListener() {}},
    document: {getElementById() {}}, setTimeout() {}, clearTimeout() {}}, {filename: file});
  function choose(target) {
    hooks.language.value = target;
    hooks.language.onchange();
  }
  return {calls, hooks, choose};
}

test("Use the current settings waits for the debounced change", async () => {
  const {calls, hooks, choose} = browser();
  choose("fr");
  await hooks.act("c", "apply");
  assert.deepEqual(calls, [["/api/options", {target: "fr"}], ["/api/chapter/c/apply"]]);
});

for (const fail of [true, false]) {
  test(`new language wins when a previous save ${fail ? "fails" : "succeeds"} in flight`, async () => {
    let release, started;
    const waiting = new Promise(resolve => { started = resolve; });
    const {calls, hooks, choose} = browser(async url => {
      if (url !== "/api/options" || release) return;
      started();
      await new Promise(resolve => { release = resolve; });
      if (fail) throw new Error("not saved");
    });
    choose("fr");
    hooks.about.value = "series";
    hooks.about.oninput();
    const first = hooks.flush();
    await waiting;
    choose("it");
    const apply = hooks.act("c", "apply");
    await hooks.act("c", "stop");  // never waits behind a save
    assert.deepEqual(calls, [["/api/options", {target: "fr", about: "series"}], ["/api/chapter/c/stop"]]);
    release();
    if (fail) await assert.rejects(first, /not saved/);
    else await first;
    await apply;
    await hooks.act("c", "again");  // no stale replay
    assert.deepEqual(calls.slice(2), [["/api/options", fail ? {target: "it", about: "series"} : {target: "it"}],
      ["/api/chapter/c/apply"], ["/api/chapter/c/again"]]);
  });
}

test("failed options block Apply and are retried on Resume", async () => {
  const {calls, hooks, choose} = browser(() => {
    if (calls.length === 1) throw new Error("not saved");
  });
  choose("it");
  await assert.rejects(hooks.act("c", "apply"), /not saved/);
  await hooks.act("c", "resume");
  assert.deepEqual(calls, [["/api/options", {target: "it"}], ["/api/options", {target: "it"}], ["/api/chapter/c/resume"]]);
});

test("Save and translate again identifies the job whose names were shown", async () => {
  const {calls, hooks} = browser();
  await hooks.openNames("c");
  await hooks.again();
  assert.equal(calls[0][0], "/api/chapter/c/names");
  assert.equal(calls[0][1].again, true);
  assert.equal(calls[0][1].job, "job-en");
});
