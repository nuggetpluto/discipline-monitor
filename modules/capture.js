// Видео идёт напрямую с камеры. Сервер возвращает только координаты и состояние события.
export default function render({parentElement: root, data, setStateValue}) {
  const find = s => root.querySelector(s);
  const video = find("video"), preview = find("#preview"), go = find("#go");
  const sample = find("#sample"), face = find("#face"), status = find("#status");
  const eyes = find("#eyes");
  const overlay = find("canvas").getContext("2d");
  let s = root.captureState;
  if (!s) {
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 360;
    s = root.captureState = {canvas, queue: [], sample: "", phase:"idle", boxes:new Map()};
  }
  s.send = setStateValue;
  s.data = data;
  if (data.sample) s.sample = data.sample;
  const message = text => {status.textContent = text};
  // Сглаживание только для экрана. Ни один промежуточный кадр не попадает в детектор.
  function draw(now) {
    s.animation = null;
    overlay.clearRect(0,0,640,360);
    if (s.phase !== "live") return;
    overlay.lineWidth = 3;
    overlay.font = "600 16px sans-serif";
    for (const [id, box] of s.boxes) {
      if (now >= box.until) {
        s.boxes.delete(id);
        continue;
      }
      const step = Math.min(1, Math.max(0, (now - box.seen) / 85));
      box.position = box.from.map((v,i) => v + (box.to[i] - v) * step);
      const [x,y,w,h] = box.position;
      const width = overlay.measureText(box.label).width + 14;
      const left = Math.max(0, Math.min(640-width, x));
      const top = y >= 25 ? y-25 : y;
      overlay.strokeStyle = overlay.fillStyle = box.confirmed ? "#bf243a" : "#ffda54";
      overlay.strokeRect(x,y,w,h);
      overlay.fillRect(left,top,width,25);
      overlay.fillStyle = box.confirmed ? "white" : "#152529";
      overlay.fillText(box.label,left+7,top+18);
    }
    if (s.boxes.size) s.animation = requestAnimationFrame(draw);
  }
  function updateBoxes(boxes) {
    const now = performance.now();
    boxes.forEach(([name,score,x,y,w,h,confirmed,id], i) => {
      const key = id ?? name + i;
      const old = s.boxes.get(key);
      const to = [x,y,w,h];
      const from = old && now < old.until ? old.position : to;
      const label = name + " · " + Math.round(score*100) + "%" + (confirmed ? " · Событие" : "");
      s.boxes.set(key, {from, to, position:from, label, confirmed, seen:now, until:now+650});
    });
    if (s.boxes.size && s.animation == null) s.animation = requestAnimationFrame(draw);
  }
  function release() {
    clearInterval(s.timer);
    clearInterval(s.paint);
    if (s.animation != null) cancelAnimationFrame(s.animation);
    s.animation = null;
    s.boxes.clear();
    if (s.stream) s.stream.getTracks().forEach(t => t.stop());
    s.stream = null;
    video.srcObject = null;
    preview.hidden = true;
    overlay.clearRect(0,0,640,360);
  }
  function controls() {
    const idle = s.phase === "idle";
    go.disabled = s.phase === "closing";
    go.textContent = idle ? "START" : "STOP";
    go.classList.toggle("stop", !idle);
    face.hidden = !s.data.register || s.test || s.phase !== "live";
    sample.hidden = !idle || !s.sample;
    if (eyes) {
      eyes.hidden = s.phase !== "live" || !s.data.eyes;
      if (!eyes.hidden) find("#readings").textContent = s.data.eyes;
    }
  }
  function reset(text) {
    clearTimeout(s.timeout);
    release();
    s.queue = [];
    s.phase = "idle";
    s.busy = false;
    s.session = null;
    controls();
    message(text);
  }
  function flush() {
    if (s.busy || !s.session || s.phase === "idle") return;
    if (s.phase !== "closing" && !s.queue.length) return;
    const frames = s.queue.splice(0);
    const done = s.phase === "closing";
    if (frames.length) s.lastCapture = frames.at(-1)[0];
    s.busy = true;
    s.sentStop = done;
    const packet = {session:s.session, seq:++s.seq, test:s.test, frames, done};
    s.send("packet",packet);
    clearTimeout(s.timeout);
    s.timeout = setTimeout(() => {
      reset("Сервер не ответил. Обновите страницу и повторите запуск.");
    },25000);
  }
  function stop() {
    if (s.phase === "opening") return reset("Запуск отменён.");
    if (s.phase !== "live") return;
    s.phase = "closing";
    release();
    controls();
    message("Камера выключена. Завершаем обработку…");
    flush();
  }
  function tick() {
    if (s.phase !== "live") return;
    const ms = Math.round(performance.now()-s.start);
    if ((s.test && ms >= 5000) || ms >= 3600000) return stop();
    if (video.readyState < 2 || !video.videoWidth) {
      if (ms > 8000 && !s.seq) reset("Камера не передала кадры. Проверьте доступ в браузере.");
      return;
    }
    const ctx = s.canvas.getContext("2d");
    const scale = Math.min(640/video.videoWidth,360/video.videoHeight);
    const w=video.videoWidth*scale, h=video.videoHeight*scale;
    ctx.fillStyle = "black";
    ctx.fillRect(0,0,640,360);
    ctx.drawImage(video,(640-w)/2,(360-h)/2,w,h);
    // В медленной сети полезнее показывать свежие кадры. Не теряем запрос образца.
    if (s.queue.length >= 2) {
      const skipped = s.queue.shift();
      if (skipped[2]) s.queue[0][2] = true;
      s.dropped++;
    }
    s.queue.push([ms,s.canvas.toDataURL("image/jpeg",.79).split(",")[1],s.enroll]);
    s.enroll = false;
    flush();
  }
  async function start(test) {
    const session = crypto.randomUUID();
    Object.assign(s,{session, phase:"opening",test,seq:0,queue:[],busy:false,enroll:false,dropped:0});
    message(test ? "Запускаем проверку без доступа к камере…" : "Разрешите браузеру доступ к камере.");
    controls();
    try {
      let stream;
      if (test) {
        const image = new Image();
        image.src = "data:image/jpeg;base64," + s.sample;
        await image.decode();
        if (s.session !== session) return;
        const source = document.createElement("canvas");
        source.width=image.width;
        source.height=image.height;
        const draw=()=>source.getContext("2d").drawImage(image,0,0);
        draw();
        s.paint = setInterval(draw,100);
        stream = source.captureStream(10);
      } else {
        stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:960},height:{ideal:540},facingMode:"user"},audio:false});
      }
      if (s.session !== session || !video.isConnected) {stream.getTracks().forEach(t=>t.stop());return}
      s.stream=stream;
      stream.getVideoTracks()[0].onended=stop;
      video.muted=true;
      video.srcObject=stream;
      preview.hidden=false;
      s.timeout = setTimeout(()=>reset("Видео не запустилось. Проверьте камеру и повторите запуск."),12000);
      await video.play();
      if (s.session !== session) return;
      clearTimeout(s.timeout);
      s.phase="live";
      s.start=performance.now();
      controls();
      message("Отправляем первые кадры…");
      s.timer=setInterval(tick,1000/s.data.fps);
      tick();
    } catch (e) {
      if (s.session !== session) return;
      reset(e.name === "NotAllowedError" ? "Разрешите доступ к камере в настройках сайта и снова нажмите START." :
            "Не удалось открыть видео. Закройте другие приложения камеры и повторите запуск. ("+e.name+")");
    }
  }
  go.onclick=()=>s.phase==="idle"?start(false):stop();
  sample.onclick=()=>start(true);
  face.onclick=()=>{s.enroll=true;message("Посмотрите в камеру…")};
  if (s.session && data.session === s.session) {
    if (data.error) reset("Не удалось обработать кадр. Попробуйте ещё раз.");
    else if (s.busy && data.seq === s.seq) {
      clearTimeout(s.timeout);
      s.busy=false;
      const label=s.test?"Проверка без камеры":"Камера";
      const result=label+" · обработано кадров "+data.count+(s.dropped?" · пропущено "+s.dropped:"");
      if (s.sentStop) reset(result+" · готово");
      else {
        if (s.phase === "live") {
          message(data.enrollment || result);
          if (performance.now()-s.start-s.lastCapture < 1500) updateBoxes(data.boxes);
        }
        queueMicrotask(flush);
      }
    }
  }
  controls();
  const close=()=>{if(s.session)reset("Камера выключена.")};
  window.addEventListener("pagehide",close);
  return ()=>{
    window.removeEventListener("pagehide",close);
    // Streamlit также вызывает очистку при обновлении данных компонента.
    setTimeout(()=>{if(!video.isConnected)close()},0);
  };
}
