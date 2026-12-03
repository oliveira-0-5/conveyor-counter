"""Streamlit demo: count boxes crossing a line, with operational alerts and statistics.

Run locally:      uv run streamlit run demo/app.py
Deploy:           demo/requirements.txt installs a CPU-only stack (entrypoint: demo/app.py)

The app only does UI; all logic lives in the conveyor_counter package (tested), and the
counting is the same pipeline that was evaluated, with the ONNX export of model E.

Layout (one page): short header -> choose "exemplo" or "o seu vídeo" -> result panel
(annotated video on the left; count, rate and alerts on the right) -> details folded
away (rate chart, statistics, tables). The counting line is placed automatically from
the first seconds of movement (auto_line.py); manual placement is an advanced option.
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

from conveyor_counter.auto_line import estimate_line  # noqa: E402
from conveyor_counter.demo_utils import (  # noqa: E402
    ALERT_LABELS,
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

MODEL = ROOT / "models" / "yolo26n_v3.onnx"
SAMPLES = ROOT / "data" / "samples"
MAX_SECONDS = 15
SOURCE_URL = os.environ.get(
    "SOURCE_URL", "https://github.com/oliveira-0-5/conveyor-counter"
)  # public repository (AGPL-3.0 obligation)
ALERT_STYLE = {  # Streamlit status box + icon: never colour alone
    "linha_parada": (st.error, ":material/block:"),
    "encravamento": (st.error, ":material/warning:"),
    "abrandamento": (st.warning, ":material/trending_down:"),
    "sem_passagens": (st.info, ":material/schedule:"),
}
MAX_ALERT_BOXES = 3
MODE_EXAMPLES, MODE_UPLOAD = "Ver um exemplo", "Testar com o meu vídeo"

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1200px;}
.hero h1 {font-size: 2.1rem; margin-bottom: 0.2rem;}
.hero p {color: #5b6270; font-size: 1.05rem; margin-top: 0;}
.steps {display: flex; gap: 0.6rem; flex-wrap: wrap; margin: 0.4rem 0 1.2rem 0;}
.step {background: #f3f5f8; border-radius: 999px; padding: 0.25rem 0.8rem;
       font-size: 0.88rem; color: #3a404a;}
.count-card {background: #f3f5f8; border-radius: 14px; padding: 1rem 1.2rem;
             margin-bottom: 0.8rem;}
.count-card .label {color: #5b6270; font-size: 0.9rem;}
.count-card .value {font-size: 3rem; font-weight: 700; line-height: 1.1; color: #1d2330;}
.count-card .sub {color: #5b6270; font-size: 0.9rem;}
</style>
"""


def num(x: float, d: int = 1) -> str:
    """Portuguese number format (decimal comma)."""
    return f"{x:.{d}f}".replace(".", ",")


def count_card(total: int, real_count: int | None) -> None:
    sub = ""
    if real_count is not None:
        diff = total - real_count
        sub = f"Contagem real: {real_count} · " + (
            "total igual" if diff == 0 else f"diferença {diff:+d}"
        )
    st.markdown(
        f'<div class="count-card"><div class="label">Caixas contadas</div>'
        f'<div class="value">{total}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def show_alerts(alerts: list) -> None:
    if not alerts:
        st.success(
            "Sem alertas: sem paragens, encravamentos nem abrandamentos.",
            icon=":material/check_circle:",
        )
        return
    order = list(ALERT_STYLE)  # most serious first, then by time
    for a in sorted(alerts, key=lambda a: (order.index(a.kind), a.start_s))[:MAX_ALERT_BOXES]:
        box, icon = ALERT_STYLE[a.kind]
        box(f"**{ALERT_LABELS[a.kind]}** · {num(a.start_s)}–{num(a.end_s)} s", icon=icon)
    if len(alerts) > MAX_ALERT_BOXES:
        st.caption(f"Mais {len(alerts) - MAX_ALERT_BOXES} alertas em «Detalhes».")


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

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.video(str(video))
        st.caption(
            "Verde = caixa já contada (com o número pela ordem da contagem). "
            "A linha vermelha é o ponto de contagem e a seta indica o sentido contado."
        )
    with right:
        count_card(stats["total"], real_count)
        a, b = st.columns(2)
        a.metric("Ritmo", f"{num(stats['por_minuto'])}/min")
        b.metric(
            "Disponibilidade",
            f"{num(100 * stats['disponibilidade'], 0)} %",
            help="Parte do tempo em que a passadeira não esteve parada",
        )
        show_alerts(alerts)

    with st.expander("Detalhes: ritmo, estatísticas e tabelas", icon=":material/insights:"):
        tab_rate, tab_stats, tab_alerts, tab_events = st.tabs(
            ["Ritmo", "Estatísticas", "Alertas", "Passagens"]
        )
        with tab_rate:
            if chart is not None:
                st.altair_chart(throughput_chart(chart.windows, chart), width="stretch")
                st.caption(
                    f"Carta de controlo c: ritmo nominal {num(chart.nominal_per_min)} caixas/min "
                    f"(primeiros {num(chart.baseline_end_s, 0)} s), janelas de "
                    f"{num(chart.window_s, 0)} s, limites c ± 3√c. Janelas abaixo do limite "
                    "inferior (a vermelho) geram um alerta de abrandamento."
                )
            else:
                window = max(2.0, round(duration_s / 8))
                windows = throughput(events["time_s"], duration_s, window)
                if len(windows):
                    st.altair_chart(throughput_chart(windows, None), width="stretch")
                st.caption(
                    "Vídeo curto demais para uma carta de controlo (são precisas, em média, "
                    f"16 caixas por janela). Ritmo em janelas de {num(window, 0)} s."
                )
        with tab_stats:
            s = st.columns(3)
            s[0].metric("Intervalo médio entre caixas", f"{num(stats['intervalo_medio_s'])} s")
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
            shown = events.assign(caixa=range(1, len(events) + 1))[["caixa", "time_s", "frame"]]
            st.dataframe(
                shown.rename(columns={"time_s": "instante (s)"}), hide_index=True, width="stretch"
            )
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
    titles = {s.meta["titulo"]: s for s in samples}
    choice = st.pills(
        "Exemplo", list(titles), default=next(iter(titles)), label_visibility="collapsed"
    )
    sample = titles[choice or next(iter(titles))]
    m = sample.meta
    st.caption(f"{m['descricao']} Fonte: [{m['fonte_nome']}]({m['fonte']}) · {m['licenca']}")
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


def manual_line(norm: Path, width: int, height: int):
    """Advanced: the user sets direction and position; shows the first frame with the line."""
    c1, c2 = st.columns([2, 3])
    with c1:
        direction = st.selectbox("Sentido do movimento", DIRECTIONS)
        position = st.slider("Posição da linha (%)", 5, 95, 50) / 100
        extent = st.slider("Extensão da linha (%)", 0, 100, (10, 90))
    line = line_from_ui(direction, position, (extent[0] / 100, extent[1] / 100), width, height)
    with c2:
        st.image(
            draw_preview(first_frame(norm), line),
            caption="Linha (vermelho) e sentido contado (seta)",
        )
    return line


def upload_mode() -> None:
    up = st.file_uploader(
        f"Vídeo de câmara fixa, até {MAX_SECONDS} s (mp4, mov, avi ou mkv)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    st.caption(
        "Funciona melhor com caixas de cartão bem visíveis e câmara parada. Corre em CPU: "
        "conte com 1 a 3 s de processamento por cada segundo de vídeo."
    )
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

    manual = st.toggle(
        "Definir a linha de contagem à mão",
        help="Por omissão, a linha é posta automaticamente a meio do percurso das caixas, "
        "perpendicular ao movimento medido nos primeiros segundos.",
    )
    line = manual_line(norm, info.width, info.height) if manual else None
    params = (key, line)
    if st.button("Contar caixas", type="primary", icon=":material/play_arrow:"):
        out = folder / "out"
        with st.status("A processar...", expanded=True) as status:
            if line is None:
                st.write("1/2 · A medir o sentido do movimento nos primeiros segundos...")
                auto = estimate_line(norm, MODEL, info.fps, info.width, info.height)
                if auto is None:
                    status.update(label="Não foi possível pôr a linha", state="error")
                    st.warning(
                        "Nos primeiros segundos nenhuma caixa se moveu o suficiente. "
                        "Ative «Definir a linha de contagem à mão» e tente outra vez."
                    )
                    return
                line = auto.line
                st.write(f"Movimento detetado: **{auto.direction}**.")
            st.write("2/2 · A detetar, seguir e contar as caixas...")
            bar = st.progress(0.0)

            def progress(done: int, total: int) -> None:
                if done % 10 == 0 or done == total:
                    bar.progress(min(1.0, done / max(total, 1)), text=f"Frame {done} de {total}")

            res = process_video(norm, MODEL, line, out, device="cpu", on_progress=progress)
            to_h264(out / "input_annotated.mp4", out / "annotated.mp4", max_width=1280)
            status.update(
                label=f"Concluído ({num(res.processing_fps)} frames/s neste servidor)",
                state="complete",
                expanded=False,
            )
        st.session_state.result = (params, out, res.fps, info.duration_s)

    result = st.session_state.get("result")
    if result and result[0] == params:
        _, out, fps, duration = result
        show_results(
            out / "annotated.mp4",
            pd.read_csv(out / "input_events.csv"),
            pd.read_csv(out / "input_tracks.csv"),
            pd.read_csv(out / "input_positions.csv"),
            fps,
            duration,
        )
    elif result:
        st.caption("A linha mudou: carregue em «Contar caixas» para atualizar.")


st.set_page_config(
    page_title="Contador de caixas", page_icon=":material/inventory_2:", layout="wide"
)
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>Contador de caixas</h1>'
    "<p>Conta as caixas de cartão que passam numa passadeira rolante e avisa quando a "
    "linha para, encrava ou abranda.</p></div>"
    '<div class="steps"><span class="step">① deteta as caixas</span>'
    '<span class="step">② segue cada uma de frame para frame</span>'
    '<span class="step">③ conta-a uma vez, quando cruza a linha</span>'
    '<span class="step">④ analisa o ritmo</span></div>',
    unsafe_allow_html=True,
)
mode = st.segmented_control(
    "Modo", [MODE_EXAMPLES, MODE_UPLOAD], default=MODE_EXAMPLES, label_visibility="collapsed"
)
if mode == MODE_UPLOAD:
    upload_mode()
else:
    examples_mode()

st.divider()
st.caption(
    "Projeto de portfolio: YOLO26n treinado neste projeto (ONNX, CPU) + ByteTrack + contagem "
    "numa linha virtual. Usa o Ultralytics YOLO (AGPL-3.0): esta demo e o "
    f"[código-fonte]({SOURCE_URL}) estão disponíveis sob a mesma licença. Os vídeos "
    "carregados são processados só neste servidor e apagados quando a sessão termina."
)
