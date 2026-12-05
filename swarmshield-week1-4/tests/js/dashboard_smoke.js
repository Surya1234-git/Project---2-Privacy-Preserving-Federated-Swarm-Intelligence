// Renders swarm/server/static/dashboard.html in jsdom against a fixture and checks the result.
// usage: node tests/js/dashboard_smoke.js <overview.json>      (needs `npm i jsdom`)
const fs = require("fs"), path = require("path");
const { JSDOM } = require("jsdom");
const html = fs.readFileSync(path.join(__dirname, "../../swarm/server/static/dashboard.html"), "utf8");
const overview = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
// hostile node id: must be shown as text, never executed or parsed as markup
overview.nodes.push({ id: "<img src=x onerror=window.__pwned=1>", class: "phone", n_train: 1, selected: 1,
  submitted: 1, validated: 0, participation_rate: 1, suspicion: 5, obs: 5, banned: true, banned_round: 3,
  in_round: false, submitted_now: false });
const errors = [];
const dom = new JSDOM(html, {
  url: "http://localhost/dashboard#token=abc", runScripts: "dangerously", pretendToBeVisual: true,
  beforeParse(w) {
    w.fetch = (u, o) => { if (o.headers["X-Admin-Token"] !== "abc") throw new Error("token not sent");
      return Promise.resolve({ status: 200, json: () => Promise.resolve(overview) }); };
    w.addEventListener("error", (e) => errors.push(String(e.message)));
  },
});
setTimeout(() => {
  const d = dom.window.document, ok = [];
  const chk = (name, cond) => { ok.push([name, !!cond]); };
  chk("no script errors", errors.length === 0);
  chk("app visible", !d.getElementById("app").hidden);
  chk("phase pill", d.getElementById("phase").textContent === overview.phase);
  chk("node tiles", d.querySelectorAll("#map .tile").length === overview.nodes.length);
  chk("banned tile for hostile id", d.querySelectorAll("#map .tile.ban").length >= 1);
  chk("accuracy chart drawn", d.querySelectorAll("#ch-acc svg path").length >= 1);
  chk("class bars", d.querySelectorAll("#classes .bar").length === Object.keys(overview.classes).length);
  chk("XSS: no injected <img>", d.querySelectorAll("img").length === 0 && !dom.window.__pwned);
  chk("hostile id shown as text", d.getElementById("sus").textContent.includes("<img src=x"));
  chk("malicious count", d.getElementById("k-ban").textContent === String(overview.banned.length));
  let fail = 0;
  ok.forEach(([n, c]) => { console.log((c ? "PASS " : "FAIL ") + n); if (!c) fail++; });
  if (errors.length) console.log(errors);
  process.exit(fail ? 1 : 0);
}, 400);
