"""Streamlit demo: count boxes crossing a line, with operational alerts and statistics.

Run locally:      uv run streamlit run demo/app.py
Deploy:           demo/requirements.txt installs a CPU-only stack (entrypoint: demo/app.py)

The app only does UI; all logic lives in the conveyor_counter package (tested), and the
counting is the same pipeline that was evaluated, with the ONNX export of model E.

Layout: header -> three tabs. "Exemplos": pick a pre-processed clip -> KPI row -> video
on the left, alerts and notes on the right -> detailed analysis folded away. "O seu
vídeo": upload, optional manual line, same result panel. "Como funciona": the pipeline,
headline results and limitations. The counting line is placed automatically from the
first seconds of movement (auto_line.py); manual placement is an advanced option.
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
)  # public repository (AGPL-3.0 obligation: the source is offered to every user)
ALERT_STYLE = {  # Streamlit status box + icon: never colour alone
    "linha_parada": (st.error, ":material/block:"),
    "encravamento": (st.error, ":material/warning:"),
    "abrandamento": (st.warning, ":material/trending_down:"),
    "sem_passagens": (st.info, ":material/schedule:"),
}
MAX_ALERT_BOXES = 3

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1180px;}
.hero {display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem;
       flex-wrap: wrap; padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: .6rem;
       background: linear-gradient(120deg, #e8f1fc 0%, #f4f7fb 55%, #ffffff 100%);
       border: 1px solid #e3e7ee;}
.hero .eyebrow {text-transform: uppercase; letter-spacing: .08em; font-size: .74rem;
                font-weight: 600; color: #257de0;}
.hero h1 {font-size: 2.2rem; margin: .1rem 0 .3rem 0; padding: 0;}
.hero p {color: #4a5262; font-size: 1.05rem; margin: 0; max-width: 620px;}
.chips {display: flex; gap: .4rem; flex-wrap: wrap;}
.chips span {background: #ffffff; border: 1px solid #d9e2ef; border-radius: 999px;
             padding: .2rem .75rem; font-size: .82rem; color: #3a404a;}
.kpi {background: #f4f6fa; border-radius: 14px; padding: .9rem 1.1rem; margin-bottom: 1rem;}
.kpi .label {color: #5b6270; font-size: .85rem;}
.kpi .value {font-size: 2.1rem; font-weight: 700; line-height: 1.25; color: #1d2330;}
.kpi .sub {color: #5b6270; font-size: .8rem;}
.kpi.main {background: #257de0;}
.kpi.main .label, .kpi.main .sub {color: #e1ecfb;}
.kpi.main .value {color: #ffffff;}
.legend {display: flex; gap: 1.1rem; flex-wrap: wrap; font-size: .84rem; color: #5b6270;
          margin-bottom: 1rem;}
.legend i {display: inline-block; width: .75rem; height: .75rem; border-radius: 3px;
           margin-right: .35rem; vertical-align: -1px;}
.footer {text-align: center; color: #8a909b; font-size: .82rem; margin-top: 2.5rem;
         padding-top: 1rem; border-top: 1px solid #e3e7ee;}
.footer a {color: #5b6270;}
</style>
"""
HERO = """
<div class="hero">
  <div>
    <div class="eyebrow">Visão computacional · projeto de portfolio</div>
    <h1>Contador de caixas</h1>
    <p>Conta as caixas de cartão que passam numa passadeira rolante e avisa quando a linha
    para, encrava ou abranda.</p>
  </div>
  <div class="chips"><span>YOLO26n</span><span>ByteTrack</span><span>ONNX · CPU</span></div>
</div>
"""
LEGEND = (  # same colours as the overlay drawn by pipeline.py
    '<div class="legend"><span><i style="background:#2ea043"></i>caixa contada</span>'
    '<span><i style="background:#7890a8"></i>ainda por contar</span>'
    '<span><i style="background:#e5383b"></i>linha de contagem (a seta indica o sentido)'
    "</span></div>"
)
STEPS = [
    (":material/center_focus_strong:", "Detetar",
     "Um YOLO26n treinado neste projeto encontra as caixas de cartão em cada imagem."),
    (":material/conversion_path:", "Seguir",
     "O ByteTrack liga as deteções de imagem para imagem e dá a cada caixa o seu percurso."),
    (":material/flag:", "Contar",
     "Cada caixa conta uma vez, quando cruza a linha no sentido do movimento."),
    (":material/monitoring:", "Analisar",
     "O ritmo é comparado com o normal: paragens, encravamentos e abrandamentos dão alerta."),
]  # fmt: skip
FOOTER = (
    f'<div class="footer">Gonçalo Oliveira · <a href="{SOURCE_URL}">Código no GitHub</a>'
    " · AGPL-3.0</div>"
)


def num(x: float, d: int = 1) -> str:
    """Portuguese number format (decimal comma)."""
    return f"{x:.{d}f}".replace(".", ",")


def kpi(label: str, value: str, sub: str, main: bool = False) -> str:
    cls = "kpi main count-card" if main else "kpi"
    return (
        f'<div class="{cls}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>'
    )


def kpi_row(stats: dict, real_count: int | None) -> None:
    if real_count is None:
        real_sub = "sem contagem de referência"
    else:
        diff = stats["total"] - real_count
        verdict = "total igual" if diff == 0 else f"diferença {diff:+d}"
        real_sub = f"contagem real: {real_count} · {verdict}"
    cards = [
        kpi("Caixas contadas", str(stats["total"]), real_sub, main=True),
        kpi("Ritmo", f"{num(stats['por_minuto'])}/min", "caixas por minuto"),
        kpi(
            "Disponibilidade",
            f"{num(100 * stats['disponibilidade'], 0)} %",
            "tempo com a passadeira a andar",
        ),
        kpi("Entre caixas", f"{num(stats['intervalo_medio_s'])} s", "intervalo médio"),
    ]
    for col, card in zip(st.columns(4), cards, strict=True):
        col.markdown(card, unsafe_allow_html=True)


def show_alerts(alerts: list) -> None:
    st.markdown("**Alertas**")
    if not alerts:
        st.success("Sem paragens, encravamentos nem abrandamentos.", icon=":material/check_circle:")
        return
    order = list(ALERT_STYLE)  # most serious first, then by time
    for a in sorted(alerts, key=lambda a: (order.index(a.kind), a.start_s))[:MAX_ALERT_BOXES]:
        box, icon = ALERT_STYLE[a.kind]
        box(f"**{ALERT_LABELS[a.kind]}** · {num(a.start_s)}–{num(a.end_s)} s", icon=icon)
    if len(alerts) > MAX_ALERT_BOXES:
        st.caption(f"Mais {len(alerts) - MAX_ALERT_BOXES} alertas na análise detalhada.")


def show_details(events, stats, alerts, chart, duration_s) -> None:
    with st.expander("Análise detalhada: ritmo, alertas e passagens", icon=":material/insights:"):
        tab_rate, tab_alerts, tab_events = st.tabs(["Ritmo", "Alertas", "Passagens"])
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
            s = st.columns(2)
            s[0].metric("Desvio-padrão do intervalo", f"{num(stats['intervalo_desvio_s'])} s")
            s[1].metric(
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
                icon=":material/download:",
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
                icon=":material/download:",
            )


def show_results(
    video: Path,
    events: pd.DataFrame,
    tracks: pd.DataFrame,
    positions: pd.DataFrame,
    fps: float,
    duration_s: float,
    real_count: int | None = None,
    about: str | None = None,
) -> None:
    stats, alerts, chart = analyze(events, tracks, positions, fps, duration_s)
    kpi_row(stats, real_count)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.video(str(video))
        st.markdown(LEGEND, unsafe_allow_html=True)
    with right:
        show_alerts(alerts)
        if about:
            st.markdown("**Sobre este vídeo**")
            st.caption(about)
    show_details(events, stats, alerts, chart, duration_s)


def examples_tab() -> None:
    samples = load_samples(SAMPLES)
    if not samples:
        st.error("Não há exemplos em data/samples (corre conveyor_counter.make_samples).")
        return
    titles = {s.meta["titulo"]: s for s in samples}
    choice = st.pills("Escolha um vídeo", list(titles), default=next(iter(titles)), key="example")
    sample = titles[choice or next(iter(titles))]
    m = sample.meta
    about = f"{m['descricao']}\n\nFonte: [{m['fonte_nome']}]({m['fonte']}) · {m['licenca']}"
    show_results(
        sample.video,
        sample.table("events"),
        sample.table("tracks"),
        sample.table("positions"),
        m["fps"],
        m["duration_s"],
        m.get("contagem_real"),
        about,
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


def prepare_upload(up) -> tuple[str, Path, Path] | None:
    """Store and normalise the upload (H.264, at most 1280 px); None if it is too long."""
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
            return None
        with st.spinner("A preparar o vídeo..."):
            to_h264(raw, norm, max_width=1280)  # also normalises .mov/.avi and big frames
        raw.unlink()
    return key, folder, norm


def upload_tab() -> None:
    with st.container(border=True):
        up = st.file_uploader(
            f"Vídeo de câmara fixa, até {MAX_SECONDS} s (mp4, mov, avi ou mkv)",
            type=["mp4", "mov", "avi", "mkv"],
        )
        st.caption(
            ":material/lightbulb: Funciona melhor com caixas de cartão bem visíveis e câmara "
            "parada. Corre em CPU: 1 a 3 s de processamento por segundo de vídeo. "
            ":material/lock: O vídeo não é guardado: é apagado quando fecha a página."
        )
    if up is None:
        return
    prepared = prepare_upload(up)
    if prepared is None:
        return
    key, folder, norm = prepared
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


def how_tab() -> None:
    cols = st.columns(4)
    for i, (col, (icon, title, text)) in enumerate(zip(cols, STEPS, strict=True), start=1):
        with col.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {i}. {title}")
            st.caption(text)

    st.markdown("#### Resultados")
    r = st.columns(3)
    r[0].metric(
        "Deteção (mAP50-95)",
        "0,60",
        help="Conjunto de teste com 282 imagens que o modelo nunca viu no treino",
        border=True,
    )
    r[1].metric(
        "Caixas de cartão em vídeos reais",
        "12 de 13",
        help="4 vídeos de stock contados à mão",
        border=True,
    )
    r[2].metric(
        "Contagem em clips sintéticos (F1)",
        "0,76",
        help="Passagens certas, a mais e a menos em 6 cenários gerados (paragens, oclusões…)",
        border=True,
    )

    st.markdown("#### Limitações")
    st.markdown(
        "- Caixas pretas e resmas de papel são detetadas com menos frequência.\n"
        "- Embalagens embrulhadas em plástico podem ser contadas como caixas.\n"
        "- A linha automática precisa de caixas em movimento nos primeiros 4 s do vídeo.\n"
        "- Testado em poucos vídeos reais: os números acima são indicativos."
    )
    st.markdown(
        f"Dados, treino, avaliação e decisões estão documentados no [repositório]({SOURCE_URL})."
    )


st.set_page_config(
    page_title="Contador de caixas", page_icon=":material/inventory_2:", layout="wide"
)
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)
tab_examples, tab_upload, tab_how = st.tabs(
    [
        ":material/play_circle: Exemplos",
        ":material/upload: O seu vídeo",
        ":material/info: Como funciona",
    ]
)
with tab_examples:
    examples_tab()
with tab_upload:
    upload_tab()
with tab_how:
    how_tab()
st.markdown(FOOTER, unsafe_allow_html=True)
