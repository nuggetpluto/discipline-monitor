import logging
import os
import sys
from contextlib import closing
from importlib import import_module, reload
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from urllib.parse import urlsplit

import cv2
import pandas as pd
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from modules.camera import LiveProcessor
from modules.enrollment import add_sample, build_matcher
from modules.observations import CAMERA_PHONE_MIN, EyeDetector
from modules.review import playback, read_log, safe_file
from modules.pipeline import default_detector, ClassroomModel, KINDS, report, run

CLOUD = globals().get("PUBLIC_APP", False)
BROWSER_CAMERA = CLOUD or os.getenv("DISCIPLINE_BROWSER_CAMERA") == "1"
if CLOUD:
    from cloud import inputs

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("DISCIPLINE_MODELS") or ROOT / "models").expanduser().resolve()
DEMO = ROOT / "demo" / "food.mp4"
ENROLLMENT = os.environ.get("DISCIPLINE_ENROLLMENT")
if ENROLLMENT:
    ENROLLMENT = Path(ENROLLMENT).expanduser().resolve()
FACE_MODELS = all((MODELS / name).is_file() for name in ("yunet.onnx", "sface.onnx"))
FACE_READY = bool(FACE_MODELS and ENROLLMENT and ENROLLMENT.is_dir())
TASK = Path(os.environ.get("DISCIPLINE_EYES") or MODELS / "face_landmarker.task")
EYES_READY = TASK.is_file() and find_spec("mediapipe") is not None
LAB = Path(os.environ["DISCIPLINE_LAB12"]) if os.environ.get("DISCIPLINE_LAB12") else None
CONTROL = LAB / "data/demo.mp4" if LAB else None
SESSION = Path(os.environ["DISCIPLINE_SESSION"]) if os.environ.get("DISCIPLINE_SESSION") else None
ARCHIVE = "Запись с камеры · работа 12"
ARCHIVE13 = "Запись с камеры · работа 13"
SESSION13 = Path(os.environ["DISCIPLINE_SESSION13"]) if os.environ.get("DISCIPLINE_SESSION13") else None
if CLOUD:
    ENROLLMENT = CONTROL = SESSION = SESSION13 = None
    FACE_READY = FACE_MODELS = EYES_READY = False
SAMPLE = "Контрольное видео · 43 с"
CAMERA = "Веб-камера"
FILE = "Видео из файла"
URL = "Видео по ссылке" if CLOUD else "Видеопоток по URL"
DEMO_NAME = "Демонстрация"
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@st.cache_resource(show_spinner=False)
def browser_module(revision):
    # Streamlit Cloud обновляет app.py, но может оставить в памяти прежний
    # компонент с JS. Перерегистрируем его один раз при изменении любого файла.
    name = "modules.browser_camera"
    return reload(sys.modules[name]) if name in sys.modules else import_module(name)


@st.cache_resource(show_spinner=False)
def get_model(models, public=CLOUD):
    if not public and models != (ROOT / "models").resolve():
        # Сохраняем явный выбор локальных весов через DISCIPLINE_MODELS.
        import torch
        torch.set_num_threads(min(3, torch.get_num_threads()))
        return ClassroomModel(models / "violations_detector.pt", models / "yolo26n-pose.pt")
    return default_detector(models, cloud=public)


@st.cache_resource(show_spinner="Подготовка моделей…")
def camera_model(models, with_eyes):
    # Не тратим время согласования WebRTC на первый импорт и прогрев моделей.
    if with_eyes:
        import mediapipe  # noqa: F401
    model = get_model(models, CLOUD)
    model.detect(np.zeros((416, 416, 3), dtype=np.uint8), .35)
    return model


@st.cache_resource(show_spinner="Загрузка моделей…")
def camera_assets(faces):
    # В кэше сервера только общедоступные веса, без данных участников.
    from models.download_faces import download, FILES
    directory = TemporaryDirectory(prefix="monitor-model-")
    folder = Path(directory.name)
    if faces:
        for name, (url, digest) in FILES.items():
            download(folder, name, url, digest)
    else:
        download(folder, "face_landmarker.task",
                 "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                 "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
        # MediaPipe загружает системные библиотеки при создании детектора.
        # Проверяем до WebRTC, не сохраняя экземпляр между сеансами.
        with closing(EyeDetector(folder / "face_landmarker.task", .75)) as probe:
            probe.read(np.zeros((240, 320, 3), dtype=np.uint8))
    return directory


class RunJob:
    def __init__(self, source, settings, recognize, upload, matcher, sample_revision):
        self.directory = TemporaryDirectory(prefix="discipline-")
        self.output = Path(self.directory.name)
        if upload is not None:
            stored = self.output / ("input" + Path(upload.name).suffix.lower())
            stored.write_bytes(upload.getbuffer())
            source = stored
        self.upload_id = getattr(upload, "file_id", None)
        self.source = source
        self.settings = settings
        self.recognize = recognize
        self.sample_revision = sample_revision
        self.stop = Event()
        self.lock = Lock()
        self.frame = None
        self.last_scene = None
        self.rows = []
        self.error = None
        self.done = False
        self.detector = get_model(MODELS, CLOUD)
        self.worker = Thread(target=self.process, args=(matcher,), daemon=True)
        self.worker.start()

    def accept(self, frame, rows):
        view = cv2.resize(frame, (720, round(720 * frame.shape[0] / frame.shape[1])))
        with self.lock:
            self.frame = view
            if view.std() > 10:
                self.last_scene = view
            self.rows = rows

    def process(self, matcher):
        try:
            source = self.source
            if CLOUD and source != DEMO:
                source = inputs.prepare(source, self.output, self.stop)
            rows = run(source, self.detector, self.output, *self.settings,
                       face_matcher=matcher, on_frame=self.accept, stop=self.stop)
            report(rows, self.output / "report.docx",
                   source="Демонстрация на фотографии Budget Bento (John Norris, COCO 293044)."
                   if self.source == DEMO else None)
            with self.lock:
                self.rows = rows
        except Exception as error:
            with self.lock:
                self.error = "Не удалось обработать видео. Проверьте формат, размер и доступность файла." if CLOUD else str(error)
        finally:
            with self.lock:
                self.done = True

    def snapshot(self):
        with self.lock:
            frame = self.last_scene if self.done and self.last_scene is not None else self.frame
            return frame, self.rows, self.error, self.done


def is_supported_url(address):
    if CLOUD:
        return inputs.supported(address)
    try:
        url = urlsplit(address)
        return (url.scheme in {"http", "https", "rtsp", "rtmp"} and bool(url.hostname)
                and url.port != 0 and not any(c.isspace() for c in address))
    except ValueError:
        return False


def download_files(output, ready):
    if ready and (output / "report.docx").is_file() and (output / "events.csv").is_file():
        for col, label, name, mime in zip(st.columns(2), ("Скачать журнал CSV", "Скачать отчёт Word"),
                                         ("events.csv", "report.docx"), ("text/csv", WORD)):
            col.download_button(label, (output / name).read_bytes(), name, mime,
                                on_click="ignore", width="stretch")


def select_clip(key, event_id):
    st.session_state[key] = event_id


def journal(rows, output=None, *, recording=False):
    st.subheader("Журнал событий")
    total_label = "Завершено" if recording else "События"
    if not rows:
        st.metric(total_label, 0)
        if not recording:
            st.caption("Обнаружений нужной длительности пока нет." if output is None else "Событий не обнаружено.")
        return
    total, known, unknown = st.columns(3)
    total.metric(total_label, len(rows))
    named_count = sum(r["identity"] != "Неизвестный" for r in rows)
    known.metric("С именем", named_count)
    unknown.metric("Без имени", len(rows) - named_count)
    data = pd.DataFrame([{"№": r["id"], "Событие": KINDS[r["kind"]],
                          "Время, с": f'{r["start"]:.1f}–{r["end"]:.1f}',
                          "Длина, с": round(r["end"] - r["start"], 2),
                          "Участник": r["identity"]} for r in rows])
    if output is None:
        st.dataframe(data, hide_index=True, width="stretch")
        if recording:
            return
    else:
        # Кнопка в строке и список над плеером управляют одним и тем же выбором.
        key = f"pick_{output.name}"
        active = st.session_state.get(key, rows[0]["id"])
        widths = [1.05, 1.55, 1.5, .9, 1.65]
        for col, title in zip(st.columns(widths, gap="small"),
                              ("Клип", "Событие", "Время, с", "Длит., с", "Участник")):
            col.caption(title)
        for row in rows:
            number = row["id"]
            cols = st.columns(widths, gap="small", vertical_alignment="center")
            cols[0].button(f"▶ {number}", key=f"play_{output.name}_{number}",
                           type="primary" if active == number else "secondary",
                           help=f"Открыть фрагмент № {number}", width="stretch",
                           on_click=select_clip, args=(key, number))
            cols[1].write(KINDS[row["kind"]])
            cols[2].write(f'{row["start"]:.1f}–{row["end"]:.1f}')
            cols[3].write(f'{row["end"]-row["start"]:.2f}')
            cols[4].write(row["identity"])
    with st.expander("Статистика по событиям"):
        st.bar_chart(data["Событие"].value_counts().rename("Событий"), horizontal=True,
                     height=100 + 26 * data["Событие"].nunique(), color="#14766a")


def export_section(rows, path):
    if path is None:
        st.info("Запустите обработку. После её завершения здесь появятся журнал и отчёт.")
        return
    st.subheader("Материалы сеанса")
    download_files(path, True)
    st.caption("Выберите эпизод на вкладке «Мониторинг», чтобы посмотреть или скачать видео.")
    if rows:
        st.dataframe(pd.DataFrame([{"№": r["id"], "Событие": KINDS[r["kind"]],
            "Макс. оценка": f'{r["confidence"]:.1%}', "Участник": r["identity"]} for r in rows]),
            hide_index=True, width="stretch")


def clip_player(rows, output):
    labels = {r["id"]: f'{KINDS[r["kind"]]} · {r["end"]-r["start"]:.2f} с · № {r["id"]}' for r in rows}
    idx = st.selectbox("Видеофрагмент", list(labels), format_func=labels.get, key=f"pick_{output.name}")
    row = next(r for r in rows if r["id"] == idx)
    original = safe_file(output, row["clip"])
    if "browser_cache" not in st.session_state:
        st.session_state.browser_cache = TemporaryDirectory(prefix="classroom-preview-")
    cache = Path(st.session_state.browser_cache.name) / output.name
    cache.mkdir(exist_ok=True)
    file = original
    try:
        file = playback(original, cache)
        st.video(str(file), format="video/mp4")
    except (OSError, ValueError, RuntimeError):
        st.warning("Предпросмотр недоступен. Скачайте оригинал для просмотра.")
    score = f'{row["confidence"]:.1%}'.replace(".", ",")
    st.caption(f"Максимальная оценка детектора за эпизод — {score}.")
    st.download_button("Скачать фрагмент", file.read_bytes(), original.name, "video/mp4",
                       on_click="ignore", width="stretch")
    if row["identity"] == "Неизвестный":
        st.caption("Неизвестный (Unknown) · нет подтверждённого совпадения с базой этого запуска.")
    if row["face"]:
        pic, text = st.columns([1, 5])
        pic.image(str(safe_file(output, row["face"])), width=86)
        text.markdown(f'**{row["identity"]}**')
        if row["kind"] in {"bottle", "food"}:
            text.caption("На нескольких кадрах кисть этого участника была рядом с предметом. Проверьте по видео, держал ли он его.")
        else:
            text.caption("Лицо из эпизода. Сопоставление выполняется после завершения события.")
    elif row["kind"] in {"bottle", "food"}:
        st.caption("Предмет обнаружен. Для имени нужны образец лица и несколько кадров, где видны лицо и кисть рядом с предметом.")
    if row["kind"] == "food":
        st.caption("Отметка означает, что еда видна в кадре не менее 1,5 с. По ней нельзя установить, ел ли участник. Закрытые упаковки могут остаться незамеченными.")
    if row["kind"] == "closed_eyes":
        st.caption("Оба глаза закрыты не менее 3 с. Чтобы оценить ситуацию, нужен просмотр записи.")
    elif row["kind"] == "phone_usage":
        st.caption("Телефон обнаружен у кисти или у уха одного человека не менее 2 с. Проверьте эпизод по видео.")


st.set_page_config(page_title="Мониторинг занятий", layout="wide", page_icon="🎓")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f7f9fb;}
[data-testid="stSidebar"] {background: #eef4f5; border-right: 1px solid #d4dde4;}
[data-testid="stMainBlockContainer"] {padding-top: 3.4rem; max-width: 1540px;}
[data-testid="stMetric"] {background: #fff; padding: .5rem 1rem; border: 1px solid #dbe5e8; border-radius: .65rem;}
[data-testid="stMetricValue"] {color: #0d6559; font-size: 1.65rem;}
[data-testid="stVideo"] video, [data-testid="stImage"] img {border-radius: .65rem;}
.st-key-camera_feed [data-stale="true"] {opacity: 1 !important; transition: none !important;}
body:has(.st-key-camera_running) [data-testid="stStatusWidget"]:has([data-testid="stStatusWidgetRunningIcon"]) {visibility: hidden;}
h1 {letter-spacing: -.035em; font-size: 2rem;}
</style>
""", unsafe_allow_html=True)
st.title("Мониторинг занятий")
st.session_state.setdefault("job", None)
st.session_state.setdefault("camera", None)
job = st.session_state.job
running = job is not None and not job.snapshot()[3]
camera = st.session_state.camera
archives = {label: folder for label, folder in [(ARCHIVE, SESSION), (ARCHIVE13, SESSION13)]
            if folder and all((folder / f).is_file() for f in ("events.csv", "report.docx"))}
examples = list(archives) + ([SAMPLE] if CONTROL and CONTROL.is_file() else []) + [DEMO_NAME]
with st.sidebar:
    st.header("Источник видео")
    sources = ["Примеры" if len(examples) > 1 else DEMO_NAME, CAMERA, FILE, URL]
    source_kind = st.radio("Источник", sources, disabled=running or bool(BROWSER_CAMERA and camera and not camera.closed), label_visibility="collapsed")
    if source_kind == "Примеры":
        source_kind = st.selectbox("Запись", examples, disabled=running, label_visibility="collapsed")
    st.divider()

monitor_tab, face_tab, export_tab = st.tabs(["Мониторинг", "Лица", "Отчёт и файлы"])
if CLOUD:
    monitor_tab.caption("Streamlit Cloud · [Код на GitHub](https://github.com/nuggetpluto/discipline-monitor)")

if camera and source_kind != CAMERA and not camera.closed:
    camera.finish()
if source_kind in archives:
    archive_path = archives[source_kind]
    with st.sidebar:
        st.markdown("**Параметры записи**")
        st.write("Порог для глаз — 0,40  \nЗакрытие глаз — от 3 с  \nТелефон у кисти — от 2 с  \nБутылка — от 1,5 с  \nБуфер — 3 с")
        st.caption("Для новой обработки выберите другой источник.")
    monitor_tab.caption(f"{source_kind} · Сохранённый сеанс без звука")
    try:
        rows = read_log(archive_path)
        with export_tab:
            export_section(rows, archive_path)
        with face_tab:
            st.subheader("Лица из сохранённых событий")
            st.caption("Сопоставление проводилось при записи. Предметы без привязки к человеку остаются без имени.")
            for r in rows:
                if r["face"]:
                    st.image(str(safe_file(archive_path, r["face"])), width=105,
                             caption=f'№ {r["id"]} · {r["identity"]}')
        left, right = monitor_tab.columns([1.13, 1], gap="medium")
        with left:
            if rows:
                clip_player(rows, archive_path)
        with right:
            journal(rows, archive_path)
            st.caption("Время в журнале указано без буфера. Фрагменты могут включать до трёх секунд после события.")
            note = archive_path / "review.txt"
            if note.is_file():
                st.subheader("Проверка по видео")
                st.text(note.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Не удалось прочитать запись. {error}")
    st.stop()

live = source_kind == CAMERA
if job is not None and st.session_state.get("job_source") != source_kind:
    job = None
locked = running or bool(live and camera and not camera.closed)
if CLOUD and live:
    try:
        TASK = Path(camera_assets(False).name) / "face_landmarker.task"
        EYES_READY = True
    except Exception:
        logging.getLogger(__name__).exception("Не удалось запустить детектор глаз")
        monitor_tab.warning("Модель глаз недоступна. Камера проверяет позу сна.")

samples = st.session_state.setdefault("samples", {})
st.session_state.setdefault("sample_revision", 0)
face_models = MODELS
with face_tab:
    st.subheader("Сопоставление лиц")
    st.write("Для бутылки и еды покажите лицо и руку с предметом одновременно. Имя появится, если на нескольких кадрах совпадёт лицо и рядом с предметом будет кисть только одного человека.")
    st.caption("Если лица нет в базе или на разных кадрах нет уверенного совпадения, в журнале будет «Неизвестный» (Unknown). Журнал обновляется после закрытия эпизода.")
    if CLOUD:
        st.caption("Фото и видео обрабатываются на сервере Streamlit. Используйте материалы с согласия участников. Снимки из событий могут войти в отчёт.")
    recognize = FACE_READY and st.checkbox("Сопоставлять лица с локальной базой", disabled=locked)
    register = False
    use_samples = False
    if CLOUD or FACE_MODELS:
        if live:
            register = st.checkbox("Использовать мой образец на время показа", disabled=locked)
            if register:
                st.info("«Запомнить лицо» добавляет человека в базу под именем «Участник-1» до STOP. Для проверки Unknown оставьте эту опцию выключенной.")
        use_samples = st.checkbox("Использовать базу сеанса", value=bool(samples),
                                  key="use_samples", disabled=locked)
        st.caption("Добавьте по одному фото на участника для камеры, файла или ссылки. База доступна только в этом сеансе браузера.")
        if CLOUD and (register or use_samples):
            try:
                face_models = Path(camera_assets(True).name)
            except Exception:
                register = use_samples = False
                st.warning("Не удалось загрузить YuNet и SFace. Сопоставление отключено. Повторите попытку позже.")
        if use_samples:
            with st.form("add_sample", clear_on_submit=True):
                alias = st.text_input("Имя или псевдоним", max_chars=32, disabled=locked)
                photo = st.file_uploader("Одно лицо на фото · JPG или PNG до 5 МБ",
                                         type=["jpg", "jpeg", "png"], max_upload_size=5, disabled=locked)
                submit = st.form_submit_button("Добавить участника", disabled=locked)
            if submit and not locked:
                try:
                    add_sample(samples, alias, photo.getvalue() if photo else None, face_models)
                except ValueError as error:
                    st.error(str(error))
                except cv2.error:
                    st.error("Не удалось обработать фото. Проверьте снимок и модели лиц.")
                else:
                    st.session_state.sample_revision += 1
                    st.success("Участник добавлен. Образец будет использован при следующем запуске.")
        if samples:
            st.write(f"Участников в базе — {len(samples)} из 20")
            for name in list(samples):
                label, remove = st.columns([3, 1])
                label.text(name)
                if remove.button("Удалить", key=f"remove_{name}", disabled=locked):
                    del samples[name]
                    st.session_state.sample_revision += 1
                    st.rerun()
            if st.button("Очистить базу сеанса", disabled=locked):
                samples.clear()
                st.session_state.sample_revision += 1
                st.rerun()
            st.caption("Удаление образца не меняет готовый отчёт. Для удаления результатов нажмите «Очистить журнал».")
    else:
        st.caption("Для сопоставления лиц установите YuNet и SFace из models/README.md.")

references = dict(samples) if use_samples else {}
sample_revision = st.session_state.sample_revision if references else 0
directory = ENROLLMENT if recognize else None
if references:
    monitor_tab.caption(f"Сопоставление включено · участников в базе сеанса — {len(references)}")
elif use_samples:
    monitor_tab.info("База сеанса пуста. Добавьте участника на вкладке «Лица» до запуска.")

with st.sidebar:
    st.subheader("Настройки")
    confidence = st.slider("Порог уверенности", .1, 1., .35, .05, disabled=locked)
    eye_mode = live and EYES_READY
    types = ("closed_eyes" if eye_mode else "sleeping", "phone_usage", "bottle", "food")
    labels = [KINDS[k] for k in types]
    chosen = st.multiselect("События", labels, default=labels, disabled=locked,
                            key="camera_types" if eye_mode else "video_types")
    classes = [k for k in types if KINDS[k] in chosen]
    with st.expander("Дополнительные настройки"):
        buffer = st.slider("Буфер записи, с", 1, 30, 3, disabled=locked)
        stride = st.slider("Обрабатывать каждый N-й кадр", 1, 5, 2, disabled=locked, key="step_video") if not live else 1
        eye_threshold, phone_threshold = .8, CAMERA_PHONE_MIN
        if eye_mode:
            eye_threshold = st.slider("Порог закрытия глаз", .20, .95, .40, .05, disabled=locked)
        if live:
            phone_threshold = st.slider("Порог для телефона", .1, 1., CAMERA_PHONE_MIN, .05, disabled=locked)
            st.caption("Телефон у кисти или уха — от 2 с. Действует больший из двух порогов. Бутылка и еда — от 1,5 с. Для бутылки порог 0,60, при дополнительной проверке ракурса — от 0,45.")
        st.caption("Еда — видимый продукт в кадре. Имя появится только после проверки кисти и лица. Закрытые упаковки распознаются не всегда.")
    settings = confidence, buffer, stride, classes
    if st.button("Очистить журнал", disabled=locked):
        if st.session_state.job is not None:
            st.session_state.job.directory.cleanup()
        if camera:
            camera.directory.cleanup()
        if "browser_cache" in st.session_state:
            st.session_state.pop("browser_cache").cleanup()
        st.session_state.job = None
        st.session_state.camera = None
        st.rerun()

missing = [name for name in ("violations_detector.pt", "yolo26n-pose.pt") if not (MODELS / name).is_file()]
if missing and not CLOUD:
    st.error("Отсутствуют файлы моделей — " + ", ".join(missing))
    st.stop()

view, stats = monitor_tab.columns([1.13, 1], gap="medium")
notice_slot = stats.empty()
stats_slot = stats.empty()
with view:
    if live:
        st.subheader("Веб-камера")
        if not classes:
            st.info("Выберите хотя бы один тип события в настройках.")
        else:
            if CLOUD:
                st.caption("START включает камеру и передачу кадров на сервер Streamlit без звука. Снимайте только с согласия участников. STOP завершает сеанс и создаёт отчёт.")
            else:
                st.caption("Видео обрабатывается локально, без звука. После Stop откроются фрагменты и отчёт.")
            if register:
                st.caption("После Start посмотрите в камеру и нажмите «Запомнить лицо».")
            prepared = camera_model(MODELS, eye_mode)

            def factory():
                matcher = build_matcher(face_models, directory, references, register)
                return LiveProcessor(prepared, settings, matcher,
                                     TASK if eye_mode else None, eye_threshold, phone_threshold,
                                     face_confidence=.75 if BROWSER_CAMERA else .5)

            if BROWSER_CAMERA:
                revision = tuple((ROOT / "modules" / name).stat().st_mtime_ns
                                 for name in ("browser_camera.py", "capture.js"))
                browser_camera = browser_module(revision)
                if "transfer" not in st.session_state or (
                        not locked and not isinstance(st.session_state.transfer, browser_camera.Transfer)):
                    st.session_state.transfer = browser_camera.Transfer()

                @st.fragment
                def camera_feed():
                    # Один и тот же компонент на протяжении сеанса. Только START и STOP
                    # меняют доступность настроек и требуют обновить всю страницу.
                    transfer = st.session_state.transfer
                    current = st.session_state.camera
                    previous_count = len(current.monitor.events) if current else 0
                    packet = st.session_state.get(browser_camera.KEY, {}).get("packet")
                    current = transfer.receive(packet, current, factory)
                    st.session_state.camera = current
                    if locked != bool(current and not current.closed):
                        st.rerun()
                    transfer.render(current, register, DEMO)
                    if current and not current.closed and len(current.monitor.events) != previous_count:
                        with stats_slot.container():
                            journal(current.monitor.snapshot(), recording=True)

                with st.container(key="camera_feed"):
                    camera_feed()
                if camera and st.session_state.transfer.test:
                    st.caption("Проверка передачи на примере с едой. Камера не включалась.")
            else:
                context = webrtc_streamer(key="classroom-camera", mode=WebRtcMode.SENDRECV,
                                          media_stream_constraints={"video": {"width": 960, "height": 540}, "audio": False},
                                          media_toggle_controls=False, video_processor_factory=factory,
                                          rtc_configuration={"iceServers": []})
                proc = context.video_processor
                if proc is not None:
                    if camera is not proc:
                        st.session_state.camera = proc
                        st.rerun()
                    if register and st.button("Запомнить лицо", type="primary"):
                        proc.enroll()
                elif camera is not None and not camera.closed:
                    camera.finish()
                    st.rerun()
    else:
        if source_kind == FILE:
            if CLOUD:
                st.caption("MP4, MOV, AVI или MKV до 50 МБ. Файл передаётся на сервер. Обрабатывается первая минута без звука. Загружайте только записи с согласия участников.")
                upload = st.file_uploader("Видеофайл", type=list(inputs.FORMATS), max_upload_size=50, disabled=running)
            else:
                upload = st.file_uploader("Видеофайл", type=["mp4", "avi", "mov", "mkv"], disabled=running)
        else:
            upload = None
        address = None
        if source_kind == URL and CLOUD:
            address = st.text_input("Ссылка на MP4, MOV, AVI или MKV", value=inputs.EXAMPLE, disabled=running)
            st.caption("Прямые HTTPS-ссылки с raw.githubusercontent.com или storage.googleapis.com без параметров. До 50 МБ, первая минута. Для других сайтов загрузите файл.")
        elif source_kind == URL:
            address = st.text_input("Адрес видео", placeholder="https://… или rtsp://…", disabled=running,
                                    value=os.environ.get("DISCIPLINE_EXAMPLE_URL", ""),
                                    help="Только доверенные источники без паролей в адресе.")
        if source_kind == SAMPLE:
            st.caption("Контрольный ролик из работы 12 · 43 с · Здесь оценивается поза сна. Закрытие глаз проверяет веб-камера.")
        if source_kind == DEMO_NAME:
            st.caption("Демо · 8,2 с · [Budget Bento](https://www.flickr.com/photos/john-norris/4321379116/), John Norris · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Снимок масштабирован и повторён.")
        source = {DEMO_NAME: DEMO, SAMPLE: CONTROL}.get(source_kind, address)
        ready = bool(upload) if source_kind == FILE else (
            source.is_file() if isinstance(source, Path) else bool(address and is_supported_url(address)))
        btn1, btn2 = st.columns(2)
        if btn1.button("Запустить", type="primary", disabled=running or not ready or not classes, width="stretch"):
            if st.session_state.job is not None:
                st.session_state.job.directory.cleanup()
            if "browser_cache" in st.session_state:
                st.session_state.pop("browser_cache").cleanup()
            st.session_state.job_source = source_kind
            st.session_state.job = RunJob(
                source, settings, recognize, upload, build_matcher(face_models, directory, references), sample_revision)
            st.rerun()
        if btn2.button("Остановить", disabled=not running, width="stretch"):
            job.stop.set()
        if not classes:
            st.info("Выберите хотя бы один тип события в настройках.")
        elif address and not ready:
            st.caption("Проверьте адрес и расширение файла." if CLOUD else "Введите прямой HTTP(S), RTSP или RTMP адрес.")
        if job is None and isinstance(source, Path) and ready:
            cap = cv2.VideoCapture(str(source))
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
            ok, frame = cap.read()
            cap.release()
            if ok:
                st.image(frame, channels="BGR", width="stretch")
            st.caption("Исходный кадр. Нажмите «Запустить» для обработки.")
        if job and not running and (job.upload_id != getattr(upload, "file_id", None) or
                                    settings != job.settings or recognize != job.recognize or
                                    sample_revision != job.sample_revision or
                                   (source_kind == URL and address != job.source)):
            st.info("Показаны результаты прошлого запуска. Для применения настроек запустите обработку ещё раз.")


frame_slot = view.empty()


@st.fragment(run_every=.65 if running or (not BROWSER_CAMERA and live and camera and not camera.closed) else None)
def results():
    rows, output, finished = [], None, False
    if live and camera is not None:
        rows, output, finished = camera.monitor.snapshot(), camera.output, camera.closed
        with notice_slot.container():
            if BROWSER_CAMERA and not finished:
                with st.container(key="camera_running"):
                    st.caption("Жёлтая рамка — обнаружение. Красная — событие достигло нужной длительности.")
                    st.caption("Завершённые события попадут в журнал. После STOP можно посмотреть клипы.")
            elif not finished:
                if camera.enrollment:
                    st.write(camera.enrollment)
                if "closed_eyes" in camera.monitor.enabled:
                    obs = camera.measurement
                    st.caption(f"Глаза · левый {obs[0]:.2f} · правый {obs[1]:.2f} · порог {camera.threshold:.2f}"
                               if obs else "Для оценки глаз нужно одно хорошо видимое лицо.")
                st.caption("Запись появится в журнале после окончания события и буфера.")
            if (finished or not BROWSER_CAMERA) and "closed_eyes" in camera.monitor.enabled:
                duration = f"{camera.monitor.longest_closed:.2f}".replace(".", ",")
                st.caption(f"Самое долгое закрытие глаз по детектору — {duration} с. Для записи нужно 3 с подряд.")
    elif not live and job is not None:
        frame, rows, error, finished = job.snapshot()
        output = job.output
        if finished and running:
            st.rerun()
        with frame_slot.container():
            if error:
                st.error(error)
            elif not finished and frame is None:
                st.info("Загружаем модели и открываем видео…")
            elif frame is not None and (not finished or not rows):
                st.image(frame, channels="BGR", width="stretch")
    if not finished:
        with stats_slot.container():
            journal(rows, recording=bool(BROWSER_CAMERA and live and camera and not camera.closed))

results()
if not running:
    done_rows, done_path = [], None
    if live and camera and camera.closed:
        done_rows, done_path = camera.monitor.snapshot(), camera.output
    elif not live and job and job.snapshot()[3]:
        done_rows, done_path = job.snapshot()[1], job.output
    with export_tab:
        export_section(done_rows, done_path)
    if done_path:
        with stats_slot.container():
            journal(done_rows, done_path)
        stats.caption("Скачать CSV и Word можно на вкладке «Отчёт и файлы».")
    if done_rows:
        with view:
            clip_player(done_rows, done_path)
else:
    export_tab.info("Отчёт будет доступен после завершения обработки.")
