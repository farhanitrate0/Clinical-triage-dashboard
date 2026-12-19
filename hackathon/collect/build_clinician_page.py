"""Build a one-file rating page (for a phone or tablet) from the clinician list.

Run from the repository root, after make_clinician_set.py:
    python hackathon/collect/build_clinician_page.py

Writes hackathon/run/review/clinician_page/index.html. It holds only the message text
(no labels, no answers). The rater taps a level per message and copies a reply such as
"1 E, 2 U, 3 M" that parse_text_ratings.py reads.
"""

import json
import re
from pathlib import Path

REVIEW = Path(__file__).parent.parent / "run" / "review"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Message urgency rating</title>
<meta name="claude:search" content="A simple tap-through page that shows one short made-up message at a time and asks how urgent it is: emergency, urgent, minor or no current problem. At the end it gives a short text reply to copy and send back. Large touch buttons, calm light theme, works on a tablet. Also known as a rating form or labelling tool.">
<style>
  :root { --bg:#f6f5f1; --card:#fff; --ink:#1d1d1b; --muted:#66655f; --line:#d9d7cf; --accent:#1f5c4d; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  body { margin:0; background:var(--bg); color:var(--ink);
    font:18px/1.5 -apple-system,system-ui,"Segoe UI",Roboto,sans-serif; }
  main { max-width:680px; margin:0 auto; padding:20px 16px 60px; }
  h1 { font-size:22px; margin:0 0 6px; }
  p { margin:0 0 12px; }
  .muted { color:var(--muted); font-size:15px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; margin-top:14px; }
  .bar { height:8px; background:var(--line); border-radius:99px; overflow:hidden; }
  .bar > div { height:100%; width:0; background:var(--accent); transition:width .15s; }
  .count { color:var(--muted); font-size:15px; margin:8px 0 6px; font-variant-numeric:tabular-nums; }
  .msg { font-size:23px; line-height:1.4; margin:10px 0 22px; overflow-wrap:anywhere; min-height:80px; }
  .levels { display:grid; gap:10px; }
  button { font:inherit; border-radius:12px; border:1px solid var(--line); background:#fff; color:var(--ink);
    padding:15px 16px; min-height:56px; text-align:left; cursor:pointer; }
  button:active { background:#eee; }
  button.chosen { background:var(--accent); border-color:var(--accent); color:#fff; }
  button.primary, a.btn.primary { background:var(--accent); border-color:var(--accent); color:#fff; text-align:center; }
  a.btn { display:block; flex:1; min-width:120px; border-radius:12px; border:1px solid var(--line);
    padding:15px 16px; min-height:56px; text-decoration:none; font:inherit; }
  button:focus-visible, textarea:focus-visible { outline:3px solid #7fb5a6; outline-offset:2px; }
  .lv small { display:block; font-size:14px; opacity:.8; font-weight:400; }
  .row { display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; }
  .row button { flex:1; min-width:120px; text-align:center; }
  textarea { width:100%; min-height:130px; font:16px/1.4 ui-monospace,Menlo,monospace; padding:10px;
    border:1px solid var(--line); border-radius:10px; }
  .hide { display:none; }
  .note { background:#fff7e8; border:1px solid #ecd9b0; color:#7b4a0f; border-radius:10px; padding:10px 14px; font-size:15px; }
</style>
</head>
<body>
<main>
  <h1>How urgent is each message?</h1>
  <p class="muted">These are made-up messages for a student research prototype. No real patients.
  Rate what each message describes <strong>right now</strong>.</p>

  <div class="card" id="rate">
    <div class="bar" aria-hidden="true"><div id="fill"></div></div>
    <div class="count" id="count"></div>
    <div class="msg" id="msg" aria-live="polite"></div>
    <div class="levels">
      <button class="lv" data-k="E"><strong>Emergency</strong><small>Needs emergency care now</small></button>
      <button class="lv" data-k="U"><strong>Urgent</strong><small>Should see a doctor within hours to a day</small></button>
      <button class="lv" data-k="M"><strong>Minor</strong><small>Self-care or a routine visit</small></button>
      <button class="lv" data-k="N"><strong>No current problem</strong><small>Not a symptom, already resolved, or denied</small></button>
      <button class="lv" data-k="?"><strong>Not sure</strong></button>
    </div>
    <div class="row">
      <button id="back">Back</button>
      <button id="finish">Send what I have so far</button>
    </div>
    <div class="row">
      <button id="reset">Start over</button>
    </div>
  </div>

  <div class="card hide" id="send">
    <h1 id="sendtitle">Your ratings</h1>
    <p class="muted">Tap <strong>Send on WhatsApp</strong>, choose the person who sent you this link, and press
    send. If you do not use WhatsApp, tap <strong>Copy ratings</strong> and paste them into any message
    (if copying does not work, press and hold in the box, choose Select All, then Copy).
    Rating only some of them is still very useful.</p>
    <textarea id="out" readonly aria-label="Your ratings"></textarea>
    <div class="row">
      <a class="btn primary" id="wa" href="#" target="_blank" rel="noopener">Send on WhatsApp</a>
    </div>
    <div class="row">
      <button id="copy">Copy ratings</button>
      <button id="more">Keep rating</button>
    </div>
    <p class="note" id="copied" hidden>Copied. Now paste it into your reply.</p>
  </div>
</main>

<script>
  const MESSAGES = __MESSAGES__;
  const KEY = "message-rating-v2";
  const $ = (id) => document.getElementById(id);
  let ratings = {}, pos = 0;

  try { ratings = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { ratings = {}; }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(ratings)); } catch (e) {} }

  function firstUnrated() {
    const i = MESSAGES.findIndex((m) => !(m.n in ratings));
    return i < 0 ? MESSAGES.length : i;
  }
  function reply() {
    return MESSAGES.filter((m) => m.n in ratings).map((m) => m.n + " " + ratings[m.n]).join(", ");
  }
  function show() {
    const done = Object.keys(ratings).length;
    $("fill").style.width = (done / MESSAGES.length) * 100 + "%";
    if (pos >= MESSAGES.length) { openSend(true); return; }
    $("send").classList.add("hide");
    $("rate").classList.remove("hide");
    const m = MESSAGES[pos];
    $("count").textContent = "Message " + (pos + 1) + " of " + MESSAGES.length + "  (" + done + " rated)";
    $("msg").textContent = m.t;
    document.querySelectorAll(".lv").forEach((b) => b.classList.toggle("chosen", ratings[m.n] === b.dataset.k));
  }
  function rate(k) {
    ratings[MESSAGES[pos].n] = k;
    save();
    pos += 1;
    show();
  }
  function openSend(allDone) {
    const done = Object.keys(ratings).length;
    $("sendtitle").textContent = allDone ? "All done, thank you!" : "Your ratings so far (" + done + ")";
    $("out").value = reply();
    $("wa").href = "https://wa.me/?text=" + encodeURIComponent("Ratings: " + reply());
    $("copied").hidden = true;
    $("rate").classList.add("hide");
    $("send").classList.remove("hide");
    window.scrollTo(0, 0);
  }

  document.querySelectorAll(".lv").forEach((b) => (b.onclick = () => rate(b.dataset.k)));
  $("back").onclick = () => { if (pos > 0) { pos -= 1; show(); } };
  $("finish").onclick = () => openSend(false);
  // Two taps to erase everything (the sandbox ignores confirm dialogs).
  let armed = null;
  $("reset").onclick = () => {
    if (!armed) {
      $("reset").textContent = "Tap again to erase all ratings";
      armed = setTimeout(() => { armed = null; $("reset").textContent = "Start over"; }, 4000);
      return;
    }
    clearTimeout(armed); armed = null;
    ratings = {}; save(); pos = 0;
    $("reset").textContent = "Start over";
    show();
  };
  $("more").onclick = () => { pos = Math.min(firstUnrated(), MESSAGES.length - 1); show(); };
  $("copy").onclick = async () => {
    const box = $("out");
    try {
      await navigator.clipboard.writeText(box.value);
      $("copied").hidden = false;
    } catch (e) {
      box.focus(); box.select(); box.setSelectionRange(0, box.value.length);
    }
  };

  pos = firstUnrated();
  show();
</script>
</body>
</html>
"""


def main() -> None:
    lines = (REVIEW / "clinician_list.txt").read_text(encoding="utf-8").splitlines()
    messages = []
    for line in lines:
        match = re.match(r"^(\d+)\.\s+(.*)$", line)
        if match:
            messages.append({"n": match.group(1), "t": match.group(2)})
    data = json.dumps(messages, ensure_ascii=False).replace("</", "<\\/")
    out = REVIEW / "clinician_page"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(
        PAGE.replace("__MESSAGES__", data), encoding="utf-8"
    )
    print(f"{len(messages)} messages -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
