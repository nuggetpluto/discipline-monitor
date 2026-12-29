// Запуск из папки 13: node --test tests/test_capture.mjs (Node.js 22.7+).
import assert from "node:assert/strict";
import test from "node:test";
import render from "../modules/capture.js";

const bottle = ["Бутылка", 0.94, 40, 30, 70, 120];

// Имитируем только границы компонента. Захват, очередь и отрисовку выполняет capture.js.
function browser(t) {
  t.mock.timers.enable({apis: ["Date", "setTimeout", "setInterval"]});
  t.mock.method(performance, "now", Date.now);
  const packets = [], boxes = [], requests = [];
  const track = {stop: t.mock.fn()};
  const stream = {getTracks: () => [track], getVideoTracks: () => [track]};
  const video = {readyState: 4, videoWidth: 960, videoHeight: 540,
                 isConnected: true, play: t.mock.fn(async () => {})};
  const ctx = {
    fillRect() {}, fillText(text) { this.label = text; }, measureText: () => ({width: 80}),
    clearRect() { boxes.length = 0; },
    strokeRect(...coords) { boxes.push(coords); },
  };
  const canvas = () => ({
    getContext: () => ({drawImage() {}, fillRect() {}}), captureStream: () => stream,
    toDataURL: () => "data:image/jpeg;base64,ZmFrZQ==",
  });
  const elements = {
    video, canvas: {getContext: () => ctx}, "#go": {classList: {toggle() {}}},
    "#preview": {hidden: true}, "#sample": {}, "#face": {}, "#status": {},
  };
  const parentElement = {querySelector: selector => elements[selector]};
  const animation = {
    requestAnimationFrame: callback => setTimeout(() => callback(performance.now()), 16),
    cancelAnimationFrame: clearTimeout,
  };
  const globals = {
    ...animation, window: Object.assign(new EventTarget(), animation),
    document: {createElement: canvas},
    Image: class { width = 640; height = 360; async decode() {} },
    navigator: {mediaDevices: {async getUserMedia(options) {
      requests.push(options);
      return stream;
    }}},
  };
  for (const [key, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {configurable: true, value});
    t.after(() => previous ? Object.defineProperty(globalThis, key, previous) : delete globalThis[key]);
  }

  let cleanup;
  function update(packet = {}, detections = []) {
    cleanup?.();  // При повторном render Streamlit оставляет тот же DOM.
    const data = {
      session: packet.session, seq: packet.seq ?? 0, boxes: detections,
      count: packet.seq ?? 0, active: !!packet.session && !packet.done,
      fps: 6, register: true, sample: packet.session && !packet.done ? "" : "ZmFrZQ==", error: false,
    };
    cleanup = render({parentElement, data, setStateValue(key, value) {
      assert.equal(key, "packet");
      packets.push(value);
    }});
  }
  function advance(ms) {
    // У каждого вызова захвата должна быть своя метка времени.
    for (let elapsed = 0; elapsed < ms; elapsed += 20) {
      t.mock.timers.tick(Math.min(20, ms - elapsed));
    }
  }
  update();
  return {packets, boxes, requests, track, stream, video, update, advance, overlay: ctx,
          go: elements["#go"], sample: elements["#sample"], face: elements["#face"],
          preview: elements["#preview"], status: elements["#status"]};
}

test("Один пакет в пути, повторные ответы не меняют видео и рамки", async t => {
  const b = browser(t);
  await b.go.onclick();
  assert.equal(b.requests[0].audio, false);
  b.face.onclick();
  b.advance(1000);
  assert.equal(b.packets.length, 1);
  const first = b.packets[0];
  await b.update({...first, session: "чужой-сеанс"}, [bottle]);
  assert.equal(b.boxes.length, 0);
  assert.equal(b.packets.length, 1);
  await b.update(first, [bottle]);
  b.advance(40);
  assert.equal(b.packets.length, 2);
  const stamps = b.packets[1].frames.map(frame => frame[0]);
  assert.ok(stamps.length > 0 && stamps.length <= 2);
  assert.ok(stamps.every(ms => ms >= 800), "устаревшие кадры вытеснены");
  assert.deepEqual(b.boxes, [bottle.slice(2)]);
  b.advance(140);
  await b.update(first, [["Еда", 0.9, 500, 60, 35, 40]]);
  b.advance(40);
  assert.equal(b.packets.length, 2);
  assert.deepEqual(b.boxes, [bottle.slice(2)]);
  assert.equal(b.video.srcObject, b.stream);
  assert.equal(b.video.play.mock.callCount(), 1);
  assert.equal(b.preview.hidden, false);
  assert.equal(b.track.stop.mock.callCount(), 0);
  assert.equal(b.packets.flatMap(p => p.frames).filter(f => f[2]).length, 1);
});

test("После подтверждения первый доступный кадр отправляется без накопления пачки", async t => {
  const b = browser(t);
  await b.go.onclick();
  await b.update(b.packets[0]);
  assert.equal(b.packets.length, 1);
  b.advance(200);
  assert.equal(b.packets.length, 2);
  assert.equal(b.packets[1].frames.length, 1);
  assert.equal(b.packets[1].seq, 2);
});

test("Рамка движется плавно, при подтверждении события меняет цвет и подпись", async t => {
  const b = browser(t);
  await b.go.onclick();
  await b.update(b.packets[0], [[...bottle, false, 1]]);
  b.advance(200);
  assert.equal(b.boxes.length, 1);
  const color = b.overlay.strokeStyle;
  assert.doesNotMatch(b.overlay.label, /Событие/);
  const moved = [...bottle];
  moved[2] += 12;
  await b.update(b.packets[1], [[...moved, true, 1]]);
  b.advance(40);
  assert.equal(b.boxes.length, 1);
  assert.ok(b.boxes[0][0] > bottle[2] && b.boxes[0][0] < moved[2]);
  b.advance(80);
  assert.deepEqual(b.boxes, [moved.slice(2)]);
  assert.notEqual(b.overlay.strokeStyle, color);
  assert.match(b.overlay.label, /Бутылка.*Событие/);
});

test("Краткий пропуск детекции не гасит рамку, устаревшая рамка исчезает", async t => {
  const b = browser(t);
  await b.go.onclick();
  b.advance(200);
  await b.update(b.packets[0], [bottle]);
  b.advance(40);
  assert.equal(b.boxes.length, 1);
  assert.ok(b.packets[1]);
  await b.update(b.packets[1], []);
  b.advance(40);
  assert.equal(b.boxes.length, 1);
  b.advance(2000);
  assert.equal(b.boxes.length, 0);
  assert.equal(b.video.srcObject, b.stream);
});

test("STOP сразу освобождает камеру, запоздалый ответ не возвращает рамку", async t => {
  const b = browser(t);
  await b.go.onclick();
  b.advance(700);
  b.go.onclick();
  assert.equal(b.track.stop.mock.callCount(), 1);
  assert.equal(b.video.srcObject, null);
  assert.equal(b.preview.hidden, true);
  assert.equal(b.packets.length, 1);
  for (let i = 0; i < b.packets.length && i < 10; i++) {
    await b.update(b.packets[i], [bottle]);
    b.advance(40);
    assert.equal(b.boxes.length, 0);
  }
  assert.equal(b.packets.filter(p => p.done).length, 1);
  assert.ok(b.packets.at(-1).done);
  assert.equal(b.go.textContent, "START");
  assert.equal(b.track.stop.mock.callCount(), 1);
});

test("Если сервер замолчал при STOP, интерфейс снова разрешает запуск", async t => {
  const b = browser(t);
  await b.go.onclick();
  b.go.onclick();
  b.advance(30000);
  assert.equal(b.go.disabled, false);
  assert.equal(b.go.textContent, "START");
  await b.go.onclick();
  assert.notEqual(b.packets.at(-1).session, b.packets[0].session);
  await b.update(b.packets[0], [bottle]);
  assert.equal(b.boxes.length, 0);
  assert.equal(b.video.srcObject, b.stream);
});

test("Уход со страницы освобождает камеру и прекращает отправку", async t => {
  const b = browser(t);
  await b.go.onclick();
  await b.update(b.packets[0], [bottle]);
  b.advance(20);
  window.dispatchEvent(new Event("pagehide"));
  b.advance(1000);
  assert.equal(b.packets.length, 1);
  assert.equal(b.track.stop.mock.callCount(), 1);
  assert.equal(b.video.srcObject, null);
  assert.equal(b.boxes.length, 0);
});

test("Проверка без камеры сама завершает сеанс через пять секунд", async t => {
  const b = browser(t);
  await b.sample.onclick();
  let ack = 0;
  for (let elapsed = 0; elapsed < 6000; elapsed += 100) {
    b.advance(100);
    assert.ok(b.packets.length - ack <= 1);
    if (b.packets[ack]) await b.update(b.packets[ack++]);
    if (elapsed < 4800) assert.equal(b.track.stop.mock.callCount(), 0);
  }
  assert.equal(b.requests.length, 0);
  assert.equal(b.track.stop.mock.callCount(), 1);
  assert.ok(b.packets.every((p, i) => p.test && p.seq === i + 1 && p.frames.length <= 2));
  assert.equal(b.packets.filter(p => p.done).length, 1);
  assert.ok(b.packets.at(-1).done);
  const times = b.packets.flatMap(p => p.frames.map(f => f[0]));
  assert.ok(times.every((ms, i) => ms < 5000 && (!i || ms > times[i-1])));
  assert.ok(times.at(-1) >= 4500);
  assert.equal(b.go.textContent, "START");
  assert.match(b.status.textContent, /готово/i);
});
