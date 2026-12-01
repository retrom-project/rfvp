// Retrom additions: MPL-2.0.
export function attachInput(canvas, send, gesture) {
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
      }
      send({kind: "cursor", x, y, inside});
      if (type !== "pointermove") {
        send({kind: "pointer", button: event.button, pressed: type === "pointerdown"});
      }
      event.preventDefault();
    });
  }
  listen(canvas, "pointerenter", event => {
    const [x, y] = point(event);
    send({kind: "cursor", x, y, inside: true});
  });
  listen(canvas, "pointerleave", () => {
    send({kind: "cursor_leave"});
  });
  const release = () => send({kind: "release"});
  listen(canvas, "pointercancel", release);
  listen(window, "blur", release);
  listen(canvas, "contextmenu", event => event.preventDefault());
  listen(
    canvas,
    "wheel",
    event => {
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
      if (pressed) gesture();
      send({kind: "key", code: event.code, pressed, repeat: Boolean(event.repeat)});
      event.preventDefault();
    });
  }
  const dispose = () => {
    release();
    for (const remove of bindings) remove();
  };
  dispose.release = release;
  dispose.setSize = (width, height) => {
    if (Number.isFinite(width) && width > 0) logicalWidth = width;
    if (Number.isFinite(height) && height > 0) logicalHeight = height;
  };
  return dispose;
}
