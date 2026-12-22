(function () {
  'use strict';

  // ---- Opening animation: a decorative logit lens ----
  // Each row is a "layer" guessing the name. Early rows are noise; every
  // letter locks in at its own depth, and the last row is the heading.
  var LAYERS = 8;
  var STEP = 150; // ms per layer
  var NOISE = 'abcdefghijklmnopqrstuvwxyz0123456789#%&*+=?/<>{}';

  var layersEl = document.querySelector('.lens-layers');
  var letters = [].slice.call(document.querySelectorAll('.lens-letter'));
  var name = letters.map(function (el) { return el.textContent || ' '; });
  var still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function noise() { return NOISE[Math.floor(Math.random() * NOISE.length)]; }

  // Spread the lock-in depths evenly, then shuffle them across the letters.
  var depth = name.map(function (_, i) { return 2 + (i % (LAYERS - 2)); });
  for (var i = depth.length - 1; i > 0; i--) {
    var j = Math.floor(Math.random() * (i + 1));
    var t = depth[i]; depth[i] = depth[j]; depth[j] = t;
  }

  var rows = [];
  for (var r = 0; r < LAYERS; r++) {
    var row = { el: document.createElement('div'), cells: [], guess: [] };
    row.el.className = 'lens-row';
    name.forEach(function (ch, c) {
      var known = r >= depth[c];
      var p = known
        ? 58 + 42 * (r - depth[c] + 1) / (LAYERS - depth[c])
        : Math.random() * 10 + 14 * r / depth[c];
      var cell = document.createElement('span');
      cell.className = 'lens-cell' + (known ? ' is-sure' : '');
      cell.style.setProperty('--p', p.toFixed(1));
      row.guess[c] = known ? ch : noise();
      cell.textContent = row.guess[c];
      row.cells.push(cell);
      row.el.appendChild(cell);
    });
    rows.push(row);
    layersEl.appendChild(row.el);
  }

  function showName(guess) {
    letters.forEach(function (el, c) {
      var ch = guess ? guess[c] : name[c];
      el.textContent = ch;
      el.classList.toggle('is-guess', ch !== name[c]);
    });
  }

  function finish() {
    rows.forEach(function (row) {
      row.el.classList.add('is-on');
      row.cells.forEach(function (cell, c) { cell.textContent = row.guess[c]; });
    });
    showName();
    // Afterwards, pointing at a layer shows what it would have said.
    rows.forEach(function (row) {
      row.el.addEventListener('pointerenter', function () { showName(row.guess); });
    });
    layersEl.addEventListener('pointerleave', function () { showName(); });
  }

  if (still) {
    finish();
  } else {
    showName(name.map(noise));
    var start = null, lastFlicker = 0;
    requestAnimationFrame(function frame(now) {
      if (start === null) start = now;
      var layer = Math.floor((now - start) / STEP);
      if (layer >= LAYERS) return finish();
      if (now - lastFlicker > 45) {
        lastFlicker = now;
        rows.forEach(function (row, r) {
          if (r > layer) return;
          row.el.classList.add('is-on');
          // Only the newest layer is still making up its mind.
          row.cells.forEach(function (cell, c) {
            cell.textContent = r === layer && r < depth[c] ? noise() : row.guess[c];
          });
        });
        showName(name.map(function (ch, c) { return layer >= depth[c] ? ch : noise(); }));
      }
      requestAnimationFrame(frame);
    });
  }

  // ---- Email: decoded only after a real click, shown as "[at]" ----
  var toggle = document.getElementById('email-toggle');
  var panel = document.getElementById('email-panel');
  var status = document.getElementById('email-status');
  var AT = String.fromCharCode(64);

  function decode(hex) {
    return hex.match(/../g).map(function (h) {
      return String.fromCharCode(parseInt(h, 16) ^ 0x5b);
    }).reverse().join('');
  }

  function add(parent, tag, cls, text) {
    var el = document.createElement(tag);
    el.className = cls;
    el.textContent = text;
    if (tag === 'button') el.type = 'button';
    return parent.appendChild(el);
  }

  function fill(li) {
    var code = li.getAttribute('data-m');
    var label = li.getAttribute('data-label');
    var shown = decode(code).split(AT).join(' [at] ').replace(/\.(?=[^.]*$)/, ' [dot] ');
    add(li, 'span', 'email-label', label);
    var text = add(li, 'span', 'email-text', shown);

    var copy = add(li, 'button', 'email-copy', 'Copy');
    copy.setAttribute('aria-label', 'Copy ' + label + ' email address');
    copy.addEventListener('click', function (e) {
      if (!e.isTrusted) return;
      var done = navigator.clipboard
        ? navigator.clipboard.writeText(decode(code))
        : Promise.reject();
      done.then(function () {
        copy.textContent = 'Copied';
        status.textContent = label + ' email address copied';
        setTimeout(function () { copy.textContent = 'Copy'; status.textContent = ''; }, 1800);
      }, function () {
        // Clipboard blocked: select the text so it can be copied by hand.
        window.getSelection().selectAllChildren(text);
        status.textContent = 'Could not copy. The address is selected instead.';
      });
    });

    var write = add(li, 'button', 'email-write', 'Write');
    write.setAttribute('aria-label', 'Write to ' + label + ' email address');
    write.addEventListener('click', function (e) {
      if (e.isTrusted) window.location.href = 'mail' + 'to:' + decode(code);
    });
  }

  toggle.addEventListener('click', function (e) {
    if (!e.isTrusted) return;
    var open = panel.hidden;
    if (open && !panel.querySelector('button')) [].forEach.call(panel.children, fill);
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
  });
})();
