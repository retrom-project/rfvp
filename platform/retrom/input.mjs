// Retrom additions: MPL-2.0.
export function attachInput(canvas, send, gesture, inputGate = null) {
  const bindings = [];
  const listen = (target, name, handler, options) => {
    target.addEventListener(name, handler, options);
    bindings.push(() => target.removeEventListener(name, handler, options));
  };
  let logicalWidth = canvas.width || 1280;
  let logicalHeight = canvas.height || 720;
  const point = event => {
    const r = canvas.getBoundingClientRect();
    const x = Math.round(((event.clientX - r.left) * logicalWidth) / Math.max(r.width, 1));
    const y = Math.round(((event.clientY - r.top) * logicalHeight) / Math.max(r.height, 1));
    const inside =
      event.clientX >= r.left &&
      event.clientX < r.right &&
      event.clientY >= r.top &&
      event.clientY < r.bottom;
    return [
      Math.max(0, Math.min(logicalWidth - 1, x)),
      Math.max(0, Math.min(logicalHeight - 1, y)),
      inside,
    ];
  };
  for (const type of ["pointermove", "pointerdown", "pointerup"]) {
    listen(canvas, type, event => {
      const [x, y, inside] = point(event);
      if (type === "pointerdown") {
        canvas.focus();
        if (event.isTrusted && typeof canvas.setPointerCapture === "function") {
          try {
            canvas.setPointerCapture(event.pointerId);
          } catch {}
        }
        gesture();
        if (inputGate && !inputGate.allowPointerDown(event.button)) {
          event.preventDefault();
          return;
        }
      } else if (type === "pointerup") {
        if (inputGate && !inputGate.allowPointerUp(event.button)) {
          event.preventDefault();
          return;
        }
      } else if (inputGate && !inputGate.allowPointerMove()) {
        event.preventDefault();
        return;
      }
      if (type !== "pointerup" || !inputGate?.isBusy()) {
        send({kind: "cursor", x, y, inside});
      }
      if (type !== "pointermove") {
        send({kind: "pointer", button: event.button, pressed: type === "pointerdown"});
      }
      event.preventDefault();
    });
  }
  listen(canvas, "pointerenter", event => {
    if (inputGate && !inputGate.allowPointerMove()) return;
    const [x, y] = point(event);
    send({kind: "cursor", x, y, inside: true});
  });
  listen(canvas, "pointerleave", () => {
    if (inputGate && !inputGate.allowPointerMove()) return;
    send({kind: "cursor_leave"});
  });
  const release = () => {
    inputGate?.reset();
    send({kind: "release"});
  };
  listen(canvas, "pointercancel", release);
  listen(window, "blur", release);
  listen(canvas, "contextmenu", event => event.preventDefault());
  listen(
    canvas,
    "wheel",
    event => {
      if (inputGate && !inputGate.allowWheel()) {
        event.preventDefault();
        return;
      }
      const [x, y, inside] = point(event);
      send({kind: "cursor", x, y, inside});
      // Match winit LineDelta convention: scrolling up (deltaY < 0) produces positive wheel value.
      const delta = event.deltaY < 0 ? 1 : event.deltaY > 0 ? -1 : 0;
      if (delta !== 0) {
        send({kind: "wheel", delta});
      }
      event.preventDefault();
    },
    {passive: false},
  );
  for (const type of ["keydown", "keyup"]) {
    listen(window, type, event => {
      if (event.isComposing || event.metaKey || !event.code) return;
      const pressed = type === "keydown";
      if (pressed) {
        gesture();
        if (inputGate && !inputGate.allowKeyDown(event.code)) {
          event.preventDefault();
          return;
        }
      } else if (inputGate && !inputGate.allowKeyUp(event.code)) {
        event.preventDefault();
        return;
      }
      send({kind: "key", code: event.code, pressed, repeat: Boolean(event.repeat)});
      event.preventDefault();
    });
  }

  // Standard Gamepad polling (D-pad / left stick -> arrows, A -> Enter, B/Start -> Escape,
  // X -> Space, RB -> Ctrl skip). Costs ~0 when no gamepad is connected.
  const gamepadMap = [
    [0, "Enter"],
    [1, "Escape"],
    [2, "Space"],
    [4, "ShiftLeft"],
    [5, "ControlRight"],
    [9, "Escape"],
    [12, "ArrowUp"],
    [13, "ArrowDown"],
    [14, "ArrowLeft"],
    [15, "ArrowRight"],
  ];
  const gamepadHeld = new Set();
  let gamepadTimer = 0;
  let disposed = false;
  const pollGamepads = () => {
    if (disposed) return;
    const pads =
      typeof navigator !== "undefined" && typeof navigator.getGamepads === "function"
        ? navigator.getGamepads()
        : null;
    const next = new Set();
    if (pads) {
      for (const pad of pads) {
        if (!pad || !pad.connected) continue;
        for (const [idx, code] of gamepadMap) {
          const btn = pad.buttons?.[idx];
          if (btn && (btn.pressed || btn.value > 0.5)) next.add(code);
        }
        const ax = pad.axes?.[0] ?? 0;
        const ay = pad.axes?.[1] ?? 0;
        if (ax < -0.5) next.add("ArrowLeft");
        else if (ax > 0.5) next.add("ArrowRight");
        if (ay < -0.5) next.add("ArrowUp");
        else if (ay > 0.5) next.add("ArrowDown");
      }
    }
    for (const code of next) {
      if (!gamepadHeld.has(code)) {
        gamepadHeld.add(code);
        gesture();
        if (!inputGate || inputGate.allowKeyDown(`gp:${code}`)) {
          send({kind: "key", code, pressed: true, repeat: false});
        }
      }
    }
    for (const code of [...gamepadHeld]) {
      if (!next.has(code)) {
        gamepadHeld.delete(code);
        if (!inputGate || inputGate.allowKeyUp(`gp:${code}`)) {
          send({kind: "key", code, pressed: false, repeat: false});
        }
      }
    }
    gamepadTimer = window.setTimeout(pollGamepads, next.size > 0 || pads?.some(Boolean) ? 16 : 250);
  };
  gamepadTimer = window.setTimeout(pollGamepads, 250);

  const releaseAll = () => {
    gamepadHeld.clear();
    release();
  };
  const dispose = () => {
    disposed = true;
    window.clearTimeout(gamepadTimer);
    releaseAll();
    for (const remove of bindings) remove();
  };
  dispose.release = releaseAll;
  dispose.setSize = (width, height) => {
    if (Number.isFinite(width) && width > 0) logicalWidth = width;
    if (Number.isFinite(height) && height > 0) logicalHeight = height;
  };
  return dispose;
}
