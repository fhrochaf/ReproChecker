// The cover illustration: a seeded field of points joined by fading lines, drifting slowly.
// The colours come from the page's tokens (--blue, --teal, --ink). Still under reduced motion,
// paused while off screen, redrawn on resize. Mounted on every canvas[data-seed].
(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const token = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  function rgb(hex) {
    let h = hex.replace("#", "");
    if (h.length === 3) h = h.split("").map((c) => c + c).join("");
    const v = parseInt(h, 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255].join(", ");
  }
  function rng(text) {
    let h = 1779033703 ^ text.length;
    for (let i = 0; i < text.length; i++) {
      h = Math.imul(h ^ text.charCodeAt(i), 3432918353);
      h = (h << 13) | (h >>> 19);
    }
    return () => {
      h = Math.imul(h ^ (h >>> 16), 2246822507);
      h = Math.imul(h ^ (h >>> 13), 3266489909);
      return ((h ^= h >>> 16) >>> 0) / 4294967296;
    };
  }

  function mount(canvas) {
    const rand = rng(canvas.dataset.seed || "reprochecker");
    const blue = rgb(token("--blue", "#1f5f99")), teal = rgb(token("--teal", "#13867c")), ink = rgb(token("--ink", "#0f2a3d"));
    const nodes = Array.from({ length: 64 }, () => ({
      x: rand(), y: rand(),
      vx: (rand() - 0.5) * 0.00014, vy: (rand() - 0.5) * 0.00014,
      r: 0.8 + rand() * 1.4, hub: rand() < 0.12, phase: rand() * Math.PI * 2,
    }));
    const ctx = canvas.getContext("2d");
    const LINK = 140;
    let w = 0, h = 0, dpr = 1, visible = true, last = 0, t = 0, raf = 0;

    function size() {
      w = canvas.clientWidth; h = canvas.clientHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    function step(dt) {
      for (const n of nodes) {
        n.x += n.vx * dt; n.y += n.vy * dt;
        if (n.x < 0 || n.x > 1) n.vx = -n.vx;
        if (n.y < 0 || n.y > 1) n.vy = -n.vy;
        n.x = Math.min(1, Math.max(0, n.x)); n.y = Math.min(1, Math.max(0, n.y));
      }
    }
    function draw() {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
          const dx = (nodes[i].x - nodes[j].x) * w, dy = (nodes[i].y - nodes[j].y) * h;
          const d = Math.hypot(dx, dy);
          if (d < LINK) {
            ctx.strokeStyle = `rgba(${blue}, ${((1 - d / LINK) * 0.32).toFixed(3)})`;
            ctx.lineWidth = 0.8;
            ctx.beginPath(); ctx.moveTo(nodes[i].x * w, nodes[i].y * h); ctx.lineTo(nodes[j].x * w, nodes[j].y * h); ctx.stroke();
          }
        }
      }
      for (const n of nodes) {
        const x = n.x * w, y = n.y * h;
        if (n.hub) {
          const pulse = 0.55 + 0.45 * Math.sin(t * 0.0018 + n.phase);
          ctx.fillStyle = `rgba(${teal}, ${(0.25 + 0.5 * pulse).toFixed(3)})`;
          ctx.beginPath(); ctx.arc(x, y, n.r * 2.4, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = `rgb(${teal})`;
        } else {
          ctx.fillStyle = `rgba(${ink}, 0.5)`;
        }
        ctx.beginPath(); ctx.arc(x, y, n.r, 0, Math.PI * 2); ctx.fill();
      }
    }
    function loop(now) {
      raf = 0;
      if (!visible) return;
      const dt = Math.min(64, now - (last || now));
      last = now; t = now;
      step(dt); draw();
      raf = requestAnimationFrame(loop);
    }
    function start() { if (!raf && !reduce) raf = requestAnimationFrame((n) => { last = n; loop(n); }); }

    size(); draw();
    new ResizeObserver(() => { size(); draw(); }).observe(canvas);
    new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      if (visible) start(); else if (raf) { cancelAnimationFrame(raf); raf = 0; }
    }).observe(canvas);
    start();
  }

  window.RCArt = { mount };
  document.querySelectorAll("canvas[data-seed]").forEach(mount);
})();
