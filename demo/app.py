"""Streamlit demo: count boxes crossing a line, with operational alerts and statistics.

Run locally:      uv run streamlit run demo/app.py
Deploy:           demo/requirements.txt installs a CPU-only stack (entrypoint: demo/app.py)

The app only does UI; all logic lives in the conveyor_counter package (tested), and the
counting is the same pipeline that was evaluated in stages 5 and 6, with the ONNX model.
"""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the package is not pip-installed on the server
# Before Ultralytics is imported: never pip-install at runtime on the server (a missing
# dependency must fail loudly), and no online checks / anonymous usage events.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "1")

from conveyor_counter.demo_utils import (  # noqa: E402
    ALERT_LABELS,
    CLASS_LABELS,
    DIRECTIONS,
    alerts_table,
    draw_preview,
    first_frame,
    line_from_ui,
    load_samples,
    throughput_chart,
    to_h264,
)
from conveyor_counter.operations import analyze, throughput  # noqa: E402
from conveyor_counter.pipeline import process_video  # noqa: E402
from conveyor_counter.video import get_video_info  # noqa: E402

MODEL = ROOT / "models" / "yolo26n_pseudo.onnx"
SAMPLES = ROOT / "data" / "samples"
MAX_SECONDS = 15
SOURCE_URL = os.environ.get("SOURCE_URL", "")  # public repository (AGPL-3.0 obligation)
ALERT_STYLE = {  # Streamlit status box + icon: never colour alone
    "linha_parada": (st.error, ":material/block:"),
    "encravamento": (st.error, ":material/warning:"),
    "abrandamento": (st.warning, ":material/trending_down:"),
    "sem_passagens": (st.info, ":material/schedule:"),
}
MAX_ALERT_BOXES = 4


def num(x: float, d: int = 1) -> str:
    """Portuguese number format (decimal comma)."""
    return f"{x:.{d}f}".replace(".", ",")


def show_alerts(alerts: list) -> None:
    if not alerts:
        st.success(
            "Sem alertas: a linha funcionou sem paragens, encravamentos ou abrandamentos.",
            icon=":material/check_circle:",
        )
        return
    # most serious first, then by time; the full list is in the "Alertas" tab
    order = list(ALERT_STYLE)
    for a in sorted(alerts, key=lambda a: (order.index(a.kind), a.start_s))[:MAX_ALERT_BOXES]:
        box, icon = ALERT_STYLE[a.kind]
        detail = a.detail.replace(".", ",")  # details are built with a decimal point
        box(
            f"**{ALERT_LABELS[a.kind]}** · {num(a.start_s)}–{num(a.end_s)} s · {detail}",
            icon=icon,
        )
    if len(alerts) > MAX_ALERT_BOXES:
        st.caption(f"+ {len(alerts) - MAX_ALERT_BOXES} alertas: ver o separador «Alertas».")


def show_results(
    video: Path,
    events: pd.DataFrame,
    tracks: pd.DataFrame,
    positions: pd.DataFrame,
    fps: float,
    duration_s: float,
    real_count: int | None = None,
) -> None:
    stats, alerts, chart = analyze(events, tracks, positions, fps, duration_s)

    c = st.columns(4)
    c[0].metric("Contadas", stats["total"])
    if real_count is not None:
        c[1].metric(
            "Contagem real",
            real_count,
            delta=stats["total"] - real_count,
            delta_color="off",
            help="Diferença: contadas menos reais",
        )
    c[2].metric("Por minuto", num(stats["por_minuto"]))
    c[3].metric(
        "Disponibilidade",
        f"{num(100 * stats['disponibilidade'], 0)} %",
        help="Parte do tempo em que a passadeira não esteve parada",
    )

    show_alerts(alerts)
    st.video(str(video))

    tab_rate, tab_stats, tab_alerts, tab_events = st.tabs(
        ["Ritmo e carta de controlo", "Estatísticas", "Alertas", "Passagens"]
    )
    with tab_rate:
        if chart is not None:
            st.altair_chart(throughput_chart(chart.windows, chart), width="stretch")
            st.markdown(
                f"Carta de controlo c: ritmo nominal **{num(chart.nominal_per_min)} caixas/min** "
                f"(estimado nos primeiros {num(chart.baseline_end_s, 0)} s), janelas de "
                f"**{num(chart.window_s, 0)} s**. Limites c ± 3√c: LCI = {num(chart.lcl)}, "
                f"LC = {num(chart.centre)}, LCS = {num(chart.ucl)} caixas por janela. "
                "Uma janela abaixo do LCI (a vermelho) gera um alerta de abrandamento."
            )
            st.dataframe(chart.windows, hide_index=True, width="stretch")
        else:
            window = max(2.0, round(duration_s / 8))
            windows = throughput(events["time_s"], duration_s, window)
            if len(windows):
                st.altair_chart(throughput_chart(windows, None), width="stretch")
            st.info(
                "Vídeo curto demais para uma carta de controlo: cada janela tem de ter, em média, "
                "pelo menos 16 caixas para o limite inferior ser útil. O gráfico mostra o ritmo "
                f"em janelas de {num(window, 0)} s, sem limites.",
                icon=":material/info:",
            )
    with tab_stats:
        s = st.columns(3)
        s[0].metric(
            "Intervalo médio entre caixas",
            f"{num(stats['intervalo_medio_s'])} s",
            help="Regularidade da linha; desvio-padrão abaixo",
        )
        s[1].metric("Desvio-padrão do intervalo", f"{num(stats['intervalo_desvio_s'])} s")
        s[2].metric(
            "Tempo de passagem (mediana)",
            f"{num(stats['passagem_mediana_s'])} s",
            help="Quanto tempo cada caixa contada esteve visível: indica a velocidade",
        )
    with tab_alerts:
        table = alerts_table(alerts)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Descarregar alertas (CSV)",
            table.to_csv(index=False).encode("utf-8"),
            "alertas.csv",
            "text/csv",
        )
    with tab_events:
        st.dataframe(events, hide_index=True, width="stretch")
        st.download_button(
            "Descarregar passagens (CSV)",
            events.to_csv(index=False).encode(),
            "passagens.csv",
            "text/csv",
        )


def examples_mode() -> None:
    samples = load_samples(SAMPLES)
    if not samples:
        st.error("Não há exemplos em data/samples (corre conveyor_counter.make_samples).")
        return
    sample = st.selectbox("Exemplo", samples, format_func=lambda s: s.meta["titulo"])
    m = sample.meta
    st.markdown(f"{m['descricao']}  \nFonte: {m['fonte']} · Licença: {m['licenca']}")
    show_results(
        sample.video,
        sample.table("events"),
        sample.table("tracks"),
        sample.table("positions"),
        m["fps"],
        m["duration_s"],
        m.get("contagem_real"),
    )


def work_dir() -> Path:
    if "work_dir" not in st.session_state:
        st.session_state.work_dir = Path(tempfile.mkdtemp(prefix="contador_"))
    return st.session_state.work_dir


def upload_mode() -> None:
    st.markdown(
        f"Vídeo de câmara fixa, até **{MAX_SECONDS} s**. O processamento corre em CPU "
        "(cerca de 1 a 3 s de processamento por segundo de vídeo, consoante o servidor)."
    )
    up = st.file_uploader("Vídeo", type=["mp4", "mov", "avi", "mkv"])
    if up is None:
        return
    data = up.getvalue()
    key = hashlib.sha1(data).hexdigest()[:12]
    folder = work_dir() / key
    norm = folder / "input.mp4"
    if not norm.exists():
        folder.mkdir(parents=True, exist_ok=True)
        raw = folder / f"raw{Path(up.name).suffix.lower()}"
        raw.write_bytes(data)
        info = get_video_info(raw)
        if info.fps and info.duration_s > MAX_SECONDS + 0.5:
            st.error(f"O vídeo tem {num(info.duration_s)} s; o limite é {MAX_SECONDS} s.")
            return
        with st.spinner("A preparar o vídeo..."):
            to_h264(raw, norm, max_width=1280)  # also normalises .mov/.avi and big frames
        raw.unlink()
    info = get_video_info(norm)
    if info.duration_s > MAX_SECONDS + 0.5:
        st.error(f"O vídeo tem {num(info.duration_s)} s; o limite é {MAX_SECONDS} s.")
        return

    left, right = st.columns([3, 2])
    with right:
        direction = st.selectbox("Sentido do movimento", DIRECTIONS)
        position = (
            st.slider(
                "Posição da linha (%)",
                5,
                95,
                50,
                help="Ao longo do movimento. Escolha um troço reto, sem oclusões, "
                "onde as caixas estejam inteiras.",
            )
            / 100
        )
        extent = st.slider(
            "Extensão da linha (%)",
            0,
            100,
            (10, 90),
            help="Que parte da largura da passadeira a linha cobre.",
        )
        labels = {v: k for k, v in CLASS_LABELS.items()}
        chosen = st.multiselect("Classes a contar", list(labels), default=["caixa"])
        run = st.button("Processar", type="primary", disabled=not chosen)
    line = line_from_ui(
        direction, position, (extent[0] / 100, extent[1] / 100), info.width, info.height
    )
    with left:
        st.image(
            draw_preview(first_frame(norm), line),
            caption="Primeiro frame: linha de contagem (vermelho) e sentido contado (seta)",
        )

    classes = frozenset(labels[c] for c in chosen)
    params = (key, direction, position, tuple(extent), tuple(sorted(classes)))
    if run:
        out = folder / "out"
        bar = st.progress(0.0, text="A processar...")

        def progress(done: int, total: int) -> None:
            if done % 10 == 0 or done == total:
                bar.progress(min(1.0, done / max(total, 1)), text=f"Frame {done} de {total}")

        res = process_video(
            norm, MODEL, line, out, count_classes=set(classes), device="cpu", on_progress=progress
        )
        bar.progress(1.0, text="A converter o vídeo anotado...")
        to_h264(out / "input_annotated.mp4", out / "annotated.mp4", max_width=1280)
        bar.empty()
        st.session_state.result = (params, out, res.fps, info.duration_s, res.processing_fps)

    result = st.session_state.get("result")
    if result and result[0] == params:
        _, out, fps, duration, proc_fps = result
        st.caption(f"Processado a {num(proc_fps)} frames/s neste servidor.")
        show_results(
            out / "annotated.mp4",
            pd.read_csv(out / "input_events.csv"),
            pd.read_csv(out / "input_tracks.csv"),
            pd.read_csv(out / "input_positions.csv"),
            fps,
            duration,
        )
    elif result:
        st.caption("Os parâmetros mudaram: carregue em «Processar» para atualizar.")


st.set_page_config(
    page_title="Contador de caixas", page_icon=":material/inventory_2:", layout="wide"
)
st.title("Contador de caixas numa passadeira rolante")
st.caption(
    "Deteção (YOLO26n treinado neste projeto, ONNX) → tracking (ByteTrack) → contagem numa "
    "linha virtual (cada objeto conta uma vez, num só sentido) → alertas e estatísticas."
)
mode = st.radio(
    "Modo",
    ["Exemplos já processados", "Carregar um vídeo"],
    horizontal=True,
    label_visibility="collapsed",
)
if mode == "Exemplos já processados":
    examples_mode()
else:
    upload_mode()

st.divider()
source = f"[código-fonte]({SOURCE_URL})" if SOURCE_URL else "o código-fonte do projeto"
st.caption(
    "Projeto de portfolio. Usa o Ultralytics YOLO (AGPL-3.0): esta demo e "
    f"{source} estão disponíveis sob a mesma licença. Os vídeos carregados são processados "
    "só neste servidor e apagados quando a sessão termina."
)
