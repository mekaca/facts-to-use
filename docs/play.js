"use strict";
// Shared by the playable pages.
const $ = id => document.getElementById(id);
const chosen = name => document.querySelector(`input[name="${name}"]:checked`).value;
const onChoice = (name, run) => document.querySelectorAll(`input[name="${name}"]`).forEach(i => i.addEventListener("change", run));

function make(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

function say(head, body) {
  if ($("verdict").textContent !== head + body) $("verdict").replaceChildren(make("strong", { textContent: head }), body);
}

async function records() {
  try {
    const r = await fetch("data.json");
    if (!r.ok) throw new Error(r.status);
    return await r.json();
  } catch (e) {
    say("The recorded answers did not load.", "Check your connection and reload the page.");
    throw e;
  }
}
