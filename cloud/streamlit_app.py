"""Публичное демо без загрузки пользовательских данных и без доступа к камере."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloud.demo_detector import DemoDetector
from modules.pipeline import KINDS, report, run

SOURCE = ROOT / "demo" / "food.mp4"
REPO = "https://github.com/nuggetpluto/discipline-monitor"
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@st.cache_resource(show_spinner=False)
def detector():
    return DemoDetector()


@st.cache_data(show_spinner=False)
def preview():
    capture = cv2.VideoCapture(str(SOURCE))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, 1000)
        ok, frame = capture.read()
        if not ok:
            raise OSError("Не удалось прочитать демонстрационный ролик")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def analyze(confidence, buffer, stride):
    frames = []

    def remember(frame, _):
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 87])
        if not ok:
            raise OSError("Не удалось сохранить кадр")
        frames.append(jpg.tobytes())

    with TemporaryDirectory(prefix="demo-") as directory:
        output = Path(directory)
        rows = run(SOURCE, detector(), output, confidence, buffer, stride,
                   enabled=["food"], on_frame=remember)
        report(rows, output / "report.docx",
               source=f"Демо «Еда». Порог {confidence:.2f}, шаг {stride}, буфер {buffer} с. "
                      "Видео на основе Budget Bento, John Norris (CC BY-SA 2.0).")
        files = {name: (output / name).read_bytes()
                 for name in ["events.csv", "report.docx"] + [row["clip"] for row in rows]}
    return frames, rows, files


def clear_results():
    for key in ("result", "moment", "clip"):
        st.session_state.pop(key, None)


st.set_page_config(page_title="Мониторинг занятий", page_icon="🎓", layout="wide")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1320px; padding-top: 3.4rem;}
[data-testid="stImage"] img {border-radius: 12px;}
[data-testid="stSidebar"] {border-right: 1px solid #8295a626;}
h1 {letter-spacing: -.035em;}
</style>
""", unsafe_allow_html=True)
st.title("Мониторинг занятий")
st.caption("Демонстрация · YOLO26n · 8,2 с видео без людей и звука")
with st.sidebar:
    st.header("Настройки")
    threshold = st.slider("Порог уверенности", 0.10, 1.00, 0.35, 0.05,
                          help="Рамки с меньшей уверенностью отбрасываются.", on_change=clear_results)
    tail = st.slider("Буфер записи, с", 1, 5, 3, on_change=clear_results,
                     help="Сколько секунд сохранить после последнего обнаружения.")
    step = st.slider("Обрабатывать каждый N-й кадр", 1, 5, 2, on_change=clear_results)
    st.button("Очистить журнал", on_click=clear_results, width="stretch")
    st.divider()
    st.markdown("**Для сравнения**")
    st.write("Запусти с порогом 0,35. Затем повысь его до 0,55 и сравни число записей.")
    st.caption("При изменении настроек запусти обработку ещё раз.")
    st.markdown(f"[Исходный код и локальный запуск]({REPO}#readme)")

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.subheader("Видео")
    if st.button("Запустить", type="primary", on_click=clear_results):
        with st.spinner("Ищем объекты на кадрах и сохраняем фрагменты…"):
            st.session_state.result = analyze(threshold, tail, step)
    if "result" in st.session_state:
        frames, rows, files = st.session_state.result
        place = st.empty()
        # Демо записано при 10 кадрах/с. Отсчёт времени совпадает с журналом.
        moment = st.slider("Позиция в видео, с", 0.0, (len(frames) - 1) / 10, 1.0, 0.1,
                           format="%.1f", key="moment")
        place.image(frames[round(moment * 10)], width="stretch")
    else:
        st.image(preview(), width="stretch")
        st.caption("Исходный кадр. Нажми «Запустить», чтобы увидеть рамки и журнал.")
    st.caption("Видео на основе [Budget Bento](https://www.flickr.com/photos/john-norris/4321379116/), "
               "John Norris · [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). "
               "Снимок масштабирован и повторён в ролике.")

with right:
    st.subheader("Журнал событий")
    if "result" not in st.session_state:
        st.write("Модель ищет еду. Если объект остаётся в кадре хотя бы 1,5 секунды, "
                 "он попадает в журнал. Для каждого объекта сохраняется свой фрагмент.")
        st.info("После запуска здесь появятся интервалы, оценки уверенности и файлы для скачивания.")
    else:
        st.metric("События", len(rows))
        if rows:
            table = [{"№": r["id"], "Событие": KINDS[r["kind"]],
                      "Время, с": f'{r["start"]:.1f}–{r["end"]:.1f}',
                      "Уверенность": f'{r["confidence"]:.1%}'} for r in rows]
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption("В таблице показана максимальная уверенность по каждому объекту. "
                       "Совпадение интервалов означает, что объекты видны одновременно.")
            chosen = st.selectbox("Номер события", [r["id"] for r in rows], key="clip")
            clip = next(r["clip"] for r in rows if r["id"] == chosen)
            st.download_button("Скачать фрагмент", files[clip], Path(clip).name,
                               "video/mp4", on_click="ignore", width="stretch")
        else:
            st.info("При этих настройках устойчивых обнаружений нет. Уменьши порог и запусти ещё раз.")
        a, b = st.columns(2)
        a.download_button("Журнал CSV", files["events.csv"], "events.csv", "text/csv",
                          on_click="ignore", width="stretch")
        b.download_button("Отчёт Word", files["report.docx"], "report.docx", WORD,
                          on_click="ignore", width="stretch")
    st.divider()
    st.caption("Каждое событие нужно проверить вручную. По рамке вокруг еды нельзя определить, ест ли человек.")
    st.caption(f"В [локальной версии]({REPO}#readme) доступны свои видео, камера, потоки по ссылке и все четыре типа событий.")
