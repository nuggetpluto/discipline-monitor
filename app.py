import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit

import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from modules.pipeline import ClassroomModel, FaceMatcher, KINDS, Monitor, report, run

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("DISCIPLINE_MODELS") or ROOT / "models").expanduser().resolve()
DEMO = ROOT / "demo" / "food.mp4"
ENROLLMENT = os.environ.get("DISCIPLINE_ENROLLMENT")
if ENROLLMENT:
    ENROLLMENT = Path(ENROLLMENT).expanduser().resolve()
FACE_READY = bool(ENROLLMENT and ENROLLMENT.is_dir() and
                  all((MODELS / name).is_file() for name in ("yunet.onnx", "sface.onnx")))


@st.cache_resource(show_spinner=False)
def get_model(models):
    return ClassroomModel(models / "violations_detector.pt", models / "yolo26n-pose.pt")


def build_matcher(enabled):
    return FaceMatcher(MODELS, ENROLLMENT) if enabled and ENROLLMENT else None


class RunJob:
    def __init__(self, source, settings, recognize=False, upload=None):
        self.directory = TemporaryDirectory(prefix="discipline-")
        self.output = Path(self.directory.name)
        if upload is not None:
            stored = self.output / ("input" + Path(upload.name).suffix.lower())
            stored.write_bytes(upload.getbuffer())
            source = stored
        self.source = source
        self.settings = settings
        self.recognize = recognize
        self.stop = Event()
        self.lock = Lock()
        self.frame = None
        self.last_scene = None
        self.rows = []
        self.error = None
        self.done = False
        self.worker = Thread(target=self.process, daemon=True)
        self.worker.start()

    def accept(self, frame, rows):
        view = cv2.resize(frame, (720, round(720 * frame.shape[0] / frame.shape[1])))
        with self.lock:
            self.frame = view
            if view.std() > 10:
                self.last_scene = view
            self.rows = rows

    def process(self):
        try:
            rows = run(self.source, get_model(MODELS), self.output, *self.settings,
                       face_matcher=build_matcher(self.recognize), on_frame=self.accept, stop=self.stop)
            report(rows, self.output / "report.docx",
                   source="Демонстрация на фотографии Budget Bento (John Norris, COCO 293044)."
                   if self.source == DEMO else None)
            with self.lock:
                self.rows = rows
        except Exception as error:
            with self.lock:
                self.error = str(error)
        finally:
            with self.lock:
                self.done = True

    def snapshot(self):
        with self.lock:
            frame = self.last_scene if self.done and self.last_scene is not None else self.frame
            return frame, self.rows, self.error, self.done


class LiveProcessor(VideoProcessorBase):
    def __init__(self, settings, recognize):
        self.directory = TemporaryDirectory(prefix="discipline-webcam-")
        self.output = Path(self.directory.name)
        self.monitor = Monitor(get_model(MODELS), self.output, *settings, face_matcher=build_matcher(recognize))
        self.start = time.monotonic()
        self.closed = False

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        if self.closed:
            return frame
        annotated = self.monitor.step(image, time.monotonic() - self.start, 24.)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def finish(self):
        with self.monitor.lock:
            if not self.closed:
                self.closed = True
                report(self.monitor.finish(), self.output / "report.docx")


def is_supported_url(address):
    try:
        url = urlsplit(address)
        return (url.scheme in {"http", "https", "rtsp", "rtmp"} and bool(url.hostname)
                and url.port != 0 and not any(c.isspace() for c in address))
    except ValueError:
        return False


def visible_rows(rows, output):
    if not rows:
        st.caption("Журнал пока пуст.")
        return
    table = pd.DataFrame(rows).assign(Событие=lambda data: data["kind"].map(KINDS),
                                       Секунд=lambda data: (data["end"] - data["start"]).round(2))
    visible = table[["id", "start", "Событие", "Секунд", "identity"]].rename(
        columns={"id": "№", "start": "Время, с", "identity": "Участник"})
    st.dataframe(visible, hide_index=True, width="stretch", column_config={
        "№": st.column_config.NumberColumn(width=35),
        "Время, с": st.column_config.NumberColumn(format="%.1f", width=65),
        "Событие": st.column_config.TextColumn(width=128),
        "Секунд": st.column_config.NumberColumn(format="%.1f", width=56),
    })
    st.bar_chart(visible["Событие"].value_counts().rename("Событий"), horizontal=True)
    event_id = st.selectbox("Видеофрагмент", visible["№"], key="clip_selection")
    selected = next(row for row in rows if row["id"] == event_id)
    path = output / selected["clip"]
    if path.is_file():
        st.download_button("Скачать фрагмент", path.read_bytes(), path.name, "video/mp4", key="clip_download")


st.set_page_config(page_title="Мониторинг занятий", layout="wide", page_icon="▣")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f7f9fb;}
[data-testid="stSidebar"] {background: #eaf0f4; border-right: 1px solid #d4dde4;}
[data-testid="stMainBlockContainer"] {padding-top: 2.3rem; max-width: 1480px;}
[data-testid="stMetric"] {background: #fff; padding: .7rem 1rem; border: 1px solid #e1e8ed; border-radius: .55rem;}
h1 {letter-spacing: -.035em;}
</style>
""", unsafe_allow_html=True)
st.title("Мониторинг занятий")

if "job" not in st.session_state:
    st.session_state.job = None
if "camera" not in st.session_state:
    st.session_state.camera = None
job = st.session_state.job
running = job is not None and not job.snapshot()[3]

with st.sidebar:
    st.header("Настройки")
    source_kind = st.radio("Источник", ["Демонстрация", "Видео из файла", "Видеопоток по URL", "Веб-камера"],
                           disabled=running)
    confidence = st.slider("Порог уверенности", .1, 1., .35, .05, disabled=running)
    buffer = st.slider("Буфер записи, с", 1, 30, 3, disabled=running)
    stride = st.slider("Обрабатывать каждый N-й кадр", 1, 5, 2, disabled=running)
    classes = [name for name, label in KINDS.items() if st.checkbox(label, value=True, disabled=running)]
    recognize = st.checkbox("Сопоставлять лица с локальной базой", disabled=not FACE_READY or running)
    if ENROLLMENT and not FACE_READY:
        st.caption("Проверьте папку образцов и файлы YuNet и SFace по инструкции в models/README.md.")
    settings = confidence, buffer, stride, classes
    if st.button("Очистить журнал", disabled=running or (st.session_state.camera is not None and not st.session_state.camera.closed)):
        if job is not None:
            job.directory.cleanup()
        if st.session_state.camera is not None:
            st.session_state.camera.directory.cleanup()
        st.session_state.job = None
        st.session_state.camera = None
        st.rerun()

missing = [name for name in ("violations_detector.pt", "yolo26n-pose.pt") if not (MODELS / name).is_file()]
if missing:
    st.error("В папке моделей отсутствуют файлы: " + ", ".join(missing) + ". См. models/README.md.")
    st.stop()

view, journal = st.columns([5, 4], gap="large")
with view:
    st.subheader("Видео")
    upload = st.file_uploader("Видеофайл", type=["mp4", "avi", "mov", "mkv"], disabled=running) if source_kind == "Видео из файла" else None
    address = st.text_input("Адрес видео", placeholder="https://… или rtsp://…",
                            help="Используйте прямую ссылку на доверенный источник без паролей в адресе.",
                            disabled=running) if source_kind == "Видеопоток по URL" else None

    if source_kind == "Веб-камера" and not classes:
        st.info("Выберите хотя бы один тип события в настройках.")
        if st.session_state.camera is not None:
            st.session_state.camera.finish()
    elif source_kind == "Веб-камера":
        context = webrtc_streamer(key="classroom-camera", mode=WebRtcMode.SENDRECV,
                                  media_stream_constraints={"video": {"width": 640}, "audio": False},
                                  video_processor_factory=lambda: LiveProcessor(settings, recognize))
        processor = context.video_processor
        if processor is not None:
            st.session_state.camera = processor
        elif st.session_state.camera is not None:
            st.session_state.camera.finish()
    else:
        if st.session_state.camera is not None:
            st.session_state.camera.finish()
        source = DEMO if source_kind == "Демонстрация" else address
        ready = bool(upload) if source_kind == "Видео из файла" else (
            DEMO.is_file() if source_kind == "Демонстрация" else bool(address and is_supported_url(address))
        )
        controls = st.columns([1.35, 1.50, 2.45])
        if controls[0].button("Запустить", type="primary", disabled=running or not ready or not classes):
            if job is not None:
                job.directory.cleanup()
            st.session_state.camera = None
            st.session_state.job = RunJob(source, settings, recognize, upload)
            st.rerun()
        if controls[1].button("Остановить", disabled=not running):
            job.stop.set()
        if not classes:
            st.info("Выберите хотя бы один тип события в настройках.")
        elif address and not ready:
            st.caption("Введите прямой HTTP(S), RTSP или RTMP адрес.")
        elif source_kind == "Демонстрация" and not running:
            if ready:
                st.caption("Демо · 8,2 с. Два объекта на одном снимке с едой.")
            else:
                st.warning("Не найден demo/food.mp4. Восстановите файл или выберите своё видео.")


@st.fragment(run_every=.6)
def player():
    current = st.session_state.job
    if source_kind != "Веб-камера" and current is not None:
        frame, _, error, done = current.snapshot()
        if frame is not None:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
        elif not done:
            st.info("Загружаем модели и открываем видео. Первый запуск может занять больше времени.")
        if error:
            st.error(error)
        if done and running:
            st.rerun()

@st.fragment(run_every=1.2)
def dashboard():
    st.subheader("Журнал")
    camera = st.session_state.camera
    current = st.session_state.job
    if source_kind == "Веб-камера" and camera is not None:
        rows, output = camera.monitor.snapshot(), camera.output
        finished = camera.closed
    elif source_kind != "Веб-камера" and current is not None:
        _, rows, _, finished = current.snapshot()
        output = current.output
    else:
        rows, output, finished = [], None, False
    st.metric("События", len(rows))
    visible_rows(rows, output)
    if finished and (output / "report.docx").is_file():
        csv_path = output / "events.csv"
        if csv_path.is_file():
            st.download_button("Скачать журнал CSV", csv_path.read_bytes(), "events.csv", "text/csv")
        st.download_button("Скачать отчёт Word", (output / "report.docx").read_bytes(),
                           "report.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")

with view:
    player()
with journal:
    dashboard()
