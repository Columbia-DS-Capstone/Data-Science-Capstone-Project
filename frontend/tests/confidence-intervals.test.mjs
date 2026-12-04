import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { transformWithOxc } from "vite";

const file = new URL("../src/ConfidenceIntervalChart.tsx", import.meta.url);
const { code } = await transformWithOxc(readFileSync(file, "utf8"), file.pathname);
const runtime = pathToFileURL(createRequire(import.meta.url).resolve("react/jsx-runtime")).href;
const compiled = code.replace('"react/jsx-runtime"', JSON.stringify(runtime));
const { ConfidenceIntervalChart } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);
const render = (evidence, chosenFill = 0) => renderToStaticMarkup(
  createElement(ConfidenceIntervalChart, { evidence, chosenFill })
);

test("the supplied CTGAN example shows four intervals crossing zero", () => {
  const evidence = [
    { fill_level: .025, lift: -.005, lo: -.017, hi: .007 },
    { fill_level: .05, lift: -.008, lo: -.023, hi: .009 },
    { fill_level: .1, lift: -.003, lo: -.019, hi: .014 },
    { fill_level: .25, lift: -.017, lo: -.036, hi: .003 },
  ];
  const html = render(evidence);
  assert.equal((html.match(/class="ciInterval crosses"/g) ?? []).length, 4);
  assert.match(html, /class="ciZero"/);
  assert.match(html, /95% CI \[-0\.017, \+0\.007\]/);
  assert.match(html, /cleaned real-only data/);
  assert.doesNotMatch(html, /class="ciChosen"/);
});

test("interval signs, including a bound exactly at zero, determine labels", () => {
  const evidence = [
    { fill_level: .1, lift: .02, lo: .01, hi: .03 },
    { fill_level: .05, lift: -.02, lo: -.03, hi: -.01 },
    { fill_level: .025, lift: .01, lo: 0, hi: .02 },
  ];
  const original = structuredClone(evidence);
  const html = render(evidence, .1);
  assert.match(html, /ciInterval positive/);
  assert.match(html, /ciInterval negative/);
  assert.match(html, /ciInterval crosses/);
  assert.equal((html.match(/class="ciChosen"/g) ?? []).length, 1);
  assert.deepEqual(evidence, original);
});

test("zero-width intervals and an empty candidate list render safely", () => {
  const html = render([{ fill_level: .1, lift: 0, lo: 0, hi: 0 }]);
  assert.doesNotMatch(html, /NaN|Infinity/);
  assert.match(html, /cx="285"/);
  assert.match(html, /Crosses zero/);
  assert.equal(render([]), "");
});

test("the plot domain includes the point estimate even outside its percentile interval", () => {
  const html = render([{ fill_level: .1, lift: .2, lo: .01, hi: .03 }]);
  const positions = [...html.matchAll(/(?:cx|x1|x2)="([\d.]+)"/g)].map((match) => Number(match[1]));
  assert.ok(positions.length > 0);
  assert.ok(positions.every((x) => x >= 98 && x <= 472));
});
