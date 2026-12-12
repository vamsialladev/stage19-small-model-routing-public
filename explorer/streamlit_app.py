"""Stage 19 Results Explorer: stored results from the scored runs, each figure with a Source button.

No model is called, no key is read, nothing is scored and nothing is stored. Every figure comes from
`explorer/figures.toml`, which `s19.explorer.problems()` checks against the verification-log row it quotes and the
stored file it reads. The held-out emails are not here: only aggregate scores. Run it:

    python -m streamlit run explorer/streamlit_app.py

Simulated client engagement for a fictional hotel group; synthetic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st  # noqa: E402

from s19 import explorer as rx  # noqa: E402

REPO = "https://github.com/vamsialladev/stage19-small-model-routing-public"
COLOURS = {"PASS": "green", "FAIL": "red", "NOT MEASURED": "gray", "REPORTED": "gray", "PROVISIONAL": "orange"}
OVERFIT = {"fit-bank-a": "Familiar phrasing", "fit-bank-b": "New phrasing", "fit-transfer": "Real-style email"}
TABS = {
    "marks": "Marks",
    "arms": "Arms",
    "cascade": "Cascade",
    "batch": "Batch",
    "cost": "Cost",
    "latency": "Latency",
}
HONEST = (
    "- **The held-out set comes from the same generator as the training data.** Half of it (phrase bank A) uses the "
    "training phrasing; the other half (bank B) uses phrasing the model never saw. Both halves were sealed by hash "
    "before training and scored once.\n"
    "- **The transfer set is small:** 58 hand-labelled emails from an earlier stage, local arms only (the API arm "
    "was not run on it, because its personal data is not span-labelled for redaction).\n"
    "- **Latency** was measured on a free machine (one email at a time). Mark M6 was timed inside the held-out runs "
    "on a shared laptop and stays provisional, because the held-out set is never run again.\n"
    "- **Cost is an estimate from stated assumptions** (host price, volume, review time) and measured tokens; no "
    "real hotel, no real bill.\n"
    "- **Every mark is reported as registered**, PASS or FAIL, and none was loosened afterwards."
)


def badge(verdict: str) -> str:
    return f":{COLOURS[verdict]}-badge[{verdict}]"


def source_button(figure: rx.Figure, key: str) -> None:
    """The Source button: the log row and its date, the stored file and key, and the exact text quoted."""
    with st.popover("Source", key=f"src-{key}"):
        st.markdown(f"**{figure.label}**: {figure.value}  \nFrom {rx.where(figure)}")
        st.caption("Quoted word for word from the verification-log row:")
        st.code(figure.quote, language=None, wrap_lines=True)
        st.caption("The whole row:")
        st.code(rx.log_row(figure.row), language=None, wrap_lines=True)
        st.markdown(f"[Open the stored file on GitHub]({REPO}/blob/main/{figure.file})")


def figure_rows(figures: list[rx.Figure], prefix: str) -> None:
    for figure in figures:
        name, value, verdict, source = st.columns([6, 3, 2, 1.4], vertical_alignment="center")
        name.markdown(figure.label + (f"  \n:gray[{figure.note}]" if figure.note else ""))
        value.markdown(f"**{figure.value}**")
        verdict.markdown(badge(figure.verdict))
        with source:
            source_button(figure, f"{prefix}-{figure.id}")


def group_tab(figures: list[rx.Figure], group: str) -> None:
    for section, members in rx.sections(figures, group).items():
        st.subheader(section)
        figure_rows(members, group)


def overview_tab(figures: list[rx.Figure]) -> None:
    lookup = rx.by_id(figures)
    st.subheader("The fine-tuned small model overfit")
    columns = st.columns(len(OVERFIT))
    for column, (figure_id, short) in zip(columns, OVERFIT.items(), strict=True):
        figure = lookup[figure_id]
        with column:
            st.metric(short, figure.value, help=figure.label)
            st.caption(figure.note)
            source_button(figure, f"overview-{figure.id}")
    miss = lookup["safety-miss"]
    st.error(
        f"**A confident safety miss.** {miss.note} Confidence **{miss.value}**.",
        icon="⚠️",
    )
    source_button(miss, "overview-safety-miss")
    decision = lookup["decision"]
    st.markdown(f"**What the pre-registered decision rule says:** {decision.value}  \n{decision.note}")
    source_button(decision, "overview-decision")
    st.markdown(
        "**What this is.** A hotel group's guest emails classified by intent and urgency four ways: Claude Haiku 5.5 "
        "prompted (A); a small open model, Qwen3-0.6B, prompted (B); the same model fine-tuned with LoRA (C); and C "
        "quantized to 4-bit on a CPU (D). A confidence cascade sends unsure emails to the API, emails with personal "
        "data never go to the third-party API, and a batch run is compared with real time."
    )
    st.markdown("**Read these before the numbers.**")
    st.markdown(HONEST)


def evidence_tab(figures: list[rx.Figure]) -> None:
    st.markdown("Every figure in this app, with the verification-log row and the stored file it comes from.")
    st.dataframe(
        [
            {
                "ID": f.id,
                "Figure": f.label,
                "Value": f.value,
                "Verdict": f.verdict,
                "Log row": f.row,
                "Date": rx.row_date(f.row),
                "Stored file": f.file,
                "Key": f.field,
            }
            for f in figures
        ],
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="Stage 19 Small Model Routing Results Explorer", page_icon="📨", layout="wide")
    st.title("Small Model Routing Results Explorer")
    st.markdown(
        "Stage 19: a small model, fine-tuning, smart routing and batch for guest-email triage. **Simulated client "
        "engagement** for a fictional hotel group; **synthetic data**. **Stored results only:** nothing runs here, "
        "no model, no key. Every figure has a **Source** button with its verification-log row and stored file."
    )
    figures = rx.load()
    tabs = st.tabs(["Overview", *TABS.values(), "Evidence"])
    with tabs[0]:
        overview_tab(figures)
    for tab, group in zip(tabs[1:-1], TABS, strict=True):
        with tab:
            group_tab(figures, group)
    with tabs[-1]:
        evidence_tab(figures)
    st.divider()
    st.caption("Read-only: no model calls, no keys, no sign-in, no analytics. Simulated organisation; synthetic data.")


main()
