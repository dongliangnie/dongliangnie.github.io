/* Geographic rendering: D3 (ISC); land geometry: Natural Earth (public domain).
   visitors.json schema: { locations: [{ name, country, longitude, latitude, visits }] }
   Only validated, aggregate geographic records are rendered. */
(function () {
  'use strict';
  var root = document.querySelector('.visitor-map');
  if (!root || !window.d3) return;
  var canvas = root.querySelector('canvas');
  var ctx = canvas.getContext('2d');
  if (!ctx) return;
  var hint = root.querySelector('.visitor-map__hint');
  var tip = root.querySelector('.visitor-map__tooltip');
  var mode = 'globe', rotation = [-121.47, -31.23, 0], land, locations = [], hits = [];
  var width = 0, height = 0, dragging = false, last, frame;
  var home = [121.47, 31.23];
  function schedule() {
    if (!frame) frame = requestAnimationFrame(function () { frame = null; draw(); });
  }
  function draw() {
    if (!land || !width) return;
    var colors = getComputedStyle(root);
    var accent = colors.getPropertyValue('--dln-accent').trim();
    var border = colors.getPropertyValue('--dln-border').trim();
    var projection = mode === 'globe'
      ? d3.geoOrthographic().rotate(rotation).scale(Math.min(width * 0.37, height * 0.39)).translate([width / 2, height / 2 + 8]).clipAngle(90)
      : d3.geoNaturalEarth1().fitExtent([[18, 64], [width - 18, height - 32]], {type: 'Sphere'});
    var path = d3.geoPath(projection, ctx);
    ctx.clearRect(0, 0, width, height);
    function shape(data, fill, stroke, lineWidth) {
      ctx.beginPath(); path(data);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth || 0.6; ctx.stroke(); }
    }
    shape({type: 'Sphere'}, colors.getPropertyValue('--dln-surface').trim(), border);
    shape(d3.geoGraticule10(), null, border, 0.45);
    shape(land, colors.getPropertyValue('--dln-border-strong').trim(), colors.getPropertyValue('--dln-surface').trim(), 0.4);
    hits = [];
    function pin(coordinates, label, radius, isHome) {
      if (mode === 'globe' && d3.geoDistance(coordinates, projection.invert([width / 2, height / 2 + 8])) > Math.PI / 2) return;
      var point = projection(coordinates);
      ctx.beginPath(); ctx.arc(point[0], point[1], radius + 4, 0, Math.PI * 2);
      ctx.globalAlpha = 0.16; ctx.fillStyle = accent; ctx.fill(); ctx.globalAlpha = 1;
      ctx.beginPath(); ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
      ctx.fillStyle = accent; ctx.fill();
      if (isHome) {
        ctx.font = '400 11px ' + colors.getPropertyValue('--dln-font').trim(); ctx.fillStyle = colors.getPropertyValue('--dln-heading').trim();
        ctx.fillText('Shanghai', point[0] + 10, point[1] + 4);
      }
      hits.push({x: point[0], y: point[1], label: label});
    }
    locations.forEach(function (p) { pin([p.longitude, p.latitude], p.name + ': ' + p.visits + ' visits', Math.min(7, 2 + Math.sqrt(p.visits) * 0.4)); });
    pin(home, 'Shanghai · home base', 3.5, true);
  }
  function resize() {
    width = root.querySelector('.visitor-map__stage').clientWidth;
    height = Math.max(300, Math.min(460, width * 0.62));
    var ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = width * ratio; canvas.height = height * ratio;
    canvas.style.height = height + 'px'; ctx.setTransform(ratio, 0, 0, ratio, 0, 0); schedule();
  }
  root.querySelectorAll('[data-map-mode]').forEach(function (button) {
    button.addEventListener('click', function () {
      mode = button.dataset.mapMode;
      root.querySelectorAll('[data-map-mode]').forEach(function (b) { b.setAttribute('aria-pressed', String(b === button)); });
      hint.textContent = mode === 'globe' ? 'Drag to explore · Shanghai' : 'Visitor locations around the world';
      canvas.setAttribute('aria-label', mode === 'globe' ? 'Visitor globe. Drag or use arrow keys to rotate.' : 'World map of visitor locations.');
      canvas.style.touchAction = mode === 'globe' ? 'pan-y' : 'auto'; tip.hidden = true; schedule();
    });
  });
  canvas.addEventListener('pointerdown', function (event) {
    if (mode !== 'globe') return;
    dragging = true; last = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId); tip.hidden = true;
  });
  canvas.addEventListener('pointermove', function (event) {
    if (dragging) {
      rotation[0] += (event.clientX - last[0]) * 0.35;
      rotation[1] = Math.max(-80, Math.min(80, rotation[1] - (event.clientY - last[1]) * 0.35));
      last = [event.clientX, event.clientY]; schedule(); return;
    }
    var rect = canvas.getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top;
    var hit = hits.find(function (p) { return Math.hypot(p.x - x, p.y - y) < 12; });
    tip.hidden = !hit;
    if (hit) { tip.textContent = hit.label; tip.style.left = Math.min(width - 190, Math.max(8, x + 12)) + 'px'; tip.style.top = Math.max(52, y - 30) + 'px'; }
  });
  ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(function (type) { canvas.addEventListener(type, function () { dragging = false; }); });
  canvas.addEventListener('pointerleave', function () { tip.hidden = true; });
  canvas.addEventListener('keydown', function (event) {
    if (mode !== 'globe' || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    rotation[0] += event.key === 'ArrowLeft' ? -8 : event.key === 'ArrowRight' ? 8 : 0;
    rotation[1] = Math.max(-80, Math.min(80, rotation[1] + (event.key === 'ArrowUp' ? 8 : event.key === 'ArrowDown' ? -8 : 0))); schedule();
  });
  Promise.all([fetch(root.dataset.land).then(function (r) { if (!r.ok) throw Error('Map unavailable'); return r.json(); }),
    fetch(root.dataset.visitors).then(function (r) { return r.ok ? r.json() : {locations: []}; }).catch(function () { return {locations: []}; })])
    .then(function (data) {
      land = data[0];
      locations = (Array.isArray(data[1].locations) ? data[1].locations : []).filter(function (p) {
        return typeof p.name === 'string' && typeof p.country === 'string' && Number.isFinite(p.longitude) && Math.abs(p.longitude) <= 180 && Number.isFinite(p.latitude) && Math.abs(p.latitude) <= 90 && Number.isFinite(p.visits) && p.visits > 0;
      });
      if (locations.length) {
        root.querySelector('[data-map-country-card]').hidden = false;
        root.querySelector('[data-map-countries]').textContent = new Set(locations.map(function (p) { return p.country; })).size;
        root.querySelector('[data-map-summary]').textContent = 'From recorded locations';
        root.querySelector('[data-map-note]').textContent = 'Approximate visitor locations. Shanghai marks my home base.';
      }
      if (data[1].demo && /^(localhost|127\.0\.0\.1|172\.)/.test(location.hostname)) {
        root.querySelector('[data-map-note]').textContent = 'Local preview — sample visitor locations, not actual traffic.';
      }
      resize();
    }).catch(function () { root.querySelector('[data-map-note]').textContent = 'The map could not load. Please try again later.'; });
  if (window.ResizeObserver) new ResizeObserver(resize).observe(root); else window.addEventListener('resize', resize);
  if (document.fonts) document.fonts.ready.then(schedule);
  new MutationObserver(schedule).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
})();
