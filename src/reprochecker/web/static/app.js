// ReproChecker UI behaviour: reacting to run state changes (reload, tab title, optional desktop
// notification), file pickers, the directory dialog, form helpers, and moving between the cover
// and runs in place (a run slides down below the cover; the cover slides back up).
// No framework; htmx (+ morph) does the polling.
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const sheet = $("main.sheet");
  let panel = $("#run-panel");          // present when the cover layout is shown
  let hideTimer = 0;

  // ---------------------------------------------------------------- run state
  const runName = () => document.body.dataset.run || "";
  function titleFor(state) {
    if (state.startsWith("review:")) return `Review needed · ${runName()}`;
    if (state === "running") return `Running · ${runName()}`;
    return runName() ? `${runName()} · ReproChecker` : "ReproChecker";
  }
  function notify(text) {
    const key = `notified:${runName()}:${text}`;
    try {
      if (sessionStorage.getItem(key)) return;
      sessionStorage.setItem(key, "1");
    } catch { /* storage unavailable: notify anyway */ }
    if ("Notification" in window && Notification.permission === "granted") new Notification("ReproChecker", { body: text });
  }
  document.addEventListener("htmx:afterSettle", () => {
    const live = $("#live");
    if (!live) return;
    const state = live.dataset.state || "";
    document.title = titleFor(state);
    if (state === (document.body.dataset.state || "")) return;
    if (state.startsWith("review:")) notify(`Review needed: ${live.dataset.stageLabel || state.slice(7)} (${runName()})`);
    else if (state === "completed") notify(`Run finished: ${runName()}`);
    else if (state === "failed") notify(`Run failed: ${runName()}`);
    location.reload();   // the review panel and controls are rendered with the page
  });

  // ---------------------------------------------------------------- forms and controls
  const fit = (t) => { t.style.height = "auto"; t.style.height = `${t.scrollHeight + 2}px`; };

  const bell = $("#notify");
  if (bell && "Notification" in window) {
    const sync = () => { bell.hidden = Notification.permission !== "default"; };
    sync();
    bell.addEventListener("click", () => Notification.requestPermission().then(sync));
  } else if (bell) bell.hidden = true;

  // Each element is bound once, so the controls can be bound again on content loaded later.
  function once(el, fn) {
    if (el.dataset.bound) return;
    el.dataset.bound = "1";
    fn(el);
  }
  function bindControls(root = document) {
    $$("[data-picker]", root).forEach((box) => once(box, () => {
      const input = $("input[type=file]", box), label = $("[data-file]", box), clear = $("[data-clear]", box);
      const sync = () => {
        const f = input.files && input.files[0];
        label.textContent = f ? f.name : "Template";
        box.classList.toggle("chosen", !!f);
        clear.hidden = !f;
      };
      input.addEventListener("change", sync);
      clear.addEventListener("click", () => { input.value = ""; sync(); });
    }));

    // Browse...: the local server opens the system's directory dialog and returns the chosen path.
    $$("[data-browse]", root).forEach((btn) => once(btn, () => {
      const input = $(btn.dataset.browse, root) || $(btn.dataset.browse);
      const msg = $("[data-browse-msg]", btn.closest("form") || root);
      btn.addEventListener("click", async () => {
        const label = btn.textContent;
        btn.disabled = true; btn.textContent = "Choose in the dialog...";
        if (msg) msg.hidden = true;
        try {
          const r = await fetch("/api/browse-directory", { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ start: input.value }) });
          const d = await r.json();
          if (d.path) input.value = d.path;
          else if (d.error && msg) { msg.textContent = d.error; msg.hidden = false; }
        } catch {
          if (msg) { msg.textContent = "The directory dialog could not be opened; type the path instead."; msg.hidden = false; }
        } finally { btn.disabled = false; btn.textContent = label; }
      });
    }));

    $$("textarea.prose-input", root).forEach((t) => once(t, () => { fit(t); t.addEventListener("input", () => fit(t)); }));
    $$("details", root).forEach((d) => once(d, () => d.addEventListener("toggle", () => $$("textarea.prose-input", d).forEach(fit))));
    $$("input[data-autosubmit]", root).forEach((i) => once(i, () => i.addEventListener("change", () => i.files.length && i.form.submit())));
    $$("button[data-confirm]", root).forEach((b) => once(b, () => b.addEventListener("click", (e) => { if (!confirm(b.dataset.confirm)) e.preventDefault(); })));
  }
  bindControls(document);

  // ---------------------------------------------------------------- moving between the cover and runs
  async function fetchSheet(href) {
    const r = await fetch(href, { headers: { "X-Panel": "1" } });
    if (!r.ok) return null;
    const doc = new DOMParser().parseFromString(await r.text(), "text/html");
    return doc.querySelector("main.sheet");
  }

  // Shows the cover layout (the run panel closed) in the page, without a reload.
  async function ensureCover() {
    if (panel) return true;
    const fresh = await fetchSheet("/");
    if (!fresh) return false;
    sheet.innerHTML = fresh.innerHTML;
    panel = $("#run-panel", sheet);
    document.body.dataset.run = "";
    document.body.dataset.state = "";
    document.title = "ReproChecker";
    const summary = $(".switcher > summary");
    if (summary) summary.textContent = "Select run";
    if (window.htmx) htmx.process(sheet);
    bindControls(sheet);
    if (window.RCArt) $$("canvas[data-seed]", sheet).forEach((c) => RCArt.mount(c));
    else {
      await new Promise((ok) => { const s = document.createElement("script"); s.src = "/static/plexus.js"; s.onload = ok; document.head.append(s); });
    }
    return true;
  }

  function closePanel(updateUrl = true) {
    if (!panel || panel.hidden) return;
    panel.classList.remove("open");
    const done = () => { panel.hidden = true; panel.innerHTML = ""; };
    clearTimeout(hideTimer);
    if (reduce) done(); else hideTimer = setTimeout(done, 550);
    if (updateUrl && location.pathname !== "/") history.replaceState(null, "", "/");
  }

  async function openRun(href) {
    const main = await fetchSheet(href);
    if (!main || !panel) return false;
    clearTimeout(hideTimer);
    panel.innerHTML = `<div class="run-panel-bar"><button type="button" class="pill" data-close-panel>Close</button></div>${main.innerHTML}`;
    panel.hidden = false;
    if (window.htmx) htmx.process(panel);
    bindControls(panel);
    requestAnimationFrame(() => {
      panel.classList.add("open");
      panel.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    });
    return true;
  }

  function goCover(hash) {
    closePanel(false);
    const target = hash ? $(hash) : null;
    if (target) target.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
    else window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
    history.pushState({}, "", hash ? `/${hash}` : "/");
  }

  document.addEventListener("click", async (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey) return;
    if (e.target.closest("[data-close-panel]")) { e.preventDefault(); closePanel(); return; }
    const switcher = $$("details.switcher[open]").find((d) => !d.contains(e.target));
    if (switcher) switcher.removeAttribute("open");
    const a = e.target.closest("a[href]");
    if (!a) return;
    const href = a.getAttribute("href");
    // cover and New run: back to the cover layout, the run panel closed
    if (href === "/" || href === "/#new" || a.classList.contains("brand")) {
      e.preventDefault();
      const hash = href === "/#new" ? "#new" : "";
      if (!(await ensureCover())) { location.href = href; return; }
      goCover(hash);
      return;
    }
    // a run from the cover or from the run switcher: slides down below the cover
    if (a.classList.contains("run-card") || (a.closest(".switcher") && href.startsWith("/runs/"))) {
      e.preventDefault();
      if (!(await ensureCover()) || !(await openRun(href))) { location.href = href; return; }
      const summary = $(".switcher > summary");
      if (summary) summary.textContent = decodeURIComponent(href.split("/").pop());
      history.pushState({ run: href }, "", href);
    }
  });

  window.addEventListener("popstate", () => {
    if (location.pathname === "/" && panel) { closePanel(false); return; }
    location.reload();
  });

  if (runName()) document.title = titleFor(document.body.dataset.state || "");
})();
