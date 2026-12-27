/*
 * Parse Mermaid diagrams with the real Mermaid parser, in Node, without a browser.
 * Usage: node tools/mermaid_parse.js <mermaid.min.js> <blocks.json>
 * Prints {"n": N, "errs": [...]} as one JSON line. Called by tools/mermaid_check.cpp.
 *
 * The browser bundle only needs a few DOM stubs to load; DOMPurify (used to sanitize labels
 * when rendering) is unavailable without a DOM, so its two methods are shimmed. Parsing does
 * not depend on them.
 */
const fs = require("fs");
const vm = require("vm");

globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.navigator = { userAgent: "node" };
globalThis.document = {
  createElement: () => ({ setAttribute() {}, style: {}, appendChild() {}, getElementsByTagName: () => [] }),
  querySelector: () => null,
  querySelectorAll: () => [],
  getElementById: () => null,
  body: {},
  documentElement: { style: {} },
};

let src = fs.readFileSync(process.argv[2], "utf8");
src = src.split("ao.addHook(").join("(ao.addHook||(()=>{}))(")
         .split("ao.sanitize(").join("(ao.sanitize||(x=>x))(");
vm.runInThisContext(src);
const mermaid = globalThis.mermaid;
mermaid.initialize({ startOnLoad: false });

const blocks = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
(async () => {
  const errs = [];
  for (const b of blocks) {
    try {
      await mermaid.parse(b.code);
    } catch (e) {
      errs.push({ file: b.file, line: b.line, err: String((e && e.message) || e).slice(0, 400) });
    }
  }
  console.log(JSON.stringify({ n: blocks.length, errs }));
})();
