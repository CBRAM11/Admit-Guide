"""Gradio interface: profile-first school list, one-school explainer, program finder."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import gradio as gr
import pandas as pd

from admit_guide.features import FIELDS
from admit_guide.metrics import FEEDBACK, PREDICTED_PROB, UI_ACTIONS
from admit_guide.service import REACH_BELOW, SAFE_ABOVE, Profile, get_service

REPO_ROOT = Path(__file__).resolve().parents[2]
FEEDBACK_PATH = Path(os.environ.get("ADMIT_GUIDE_FEEDBACK", REPO_ROOT / "var" / "feedback.jsonl"))

DISCLAIMER = (
    "**Admit-Guide estimates, it does not decide.** Chances come from a model trained on "
    "*simulated* applicants, calibrated to each school's published admission rate. Real "
    "decisions also weigh essays, interviews, funding and fit. Graduate test requirements are "
    "mostly estimated. See the [data card](https://github.com/CBRAM11/Admit-Guide/blob/main/"
    "DATA_CARD.md) and [model card](https://github.com/CBRAM11/Admit-Guide/blob/main/reports/"
    "model_card.md)."
)


def _profile(
    gre, gpa, field, intl, english_test, english_score, pubs, months, work, sop, lor, tier
):
    toefl = ielts = None
    if intl:
        if not english_score:
            raise gr.Error("Enter your TOEFL or IELTS score.")
        if english_test == "IELTS":
            ielts = float(english_score)
        else:
            toefl = float(english_score)
    return Profile(
        gre=int(gre),
        gpa=float(gpa),
        field=field,
        is_international=bool(intl),
        toefl=toefl,
        ielts=ielts,
        research_pubs=int(pubs),
        research_months=int(months),
        work_years=float(work),
        sop_strength=int(sop),
        lor_strength=int(lor),
        undergrad_tier=int(tier),
    )


def _pct(series: pd.Series) -> pd.Series:
    return (series * 100).round(0).astype(int).astype(str) + "%"


def recommend(*args):
    *profile_args, states, control, max_tuition = args
    UI_ACTIONS.labels("recommend").inc()
    try:
        df = get_service().recommend(
            _profile(*profile_args),
            states or None,
            None if control == "Any" else control,
            float(max_tuition) if max_tuition else None,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    if df.empty:
        empty = pd.DataFrame(columns=["University", "State", "Chance"])
        return "No schools match those filters.", empty, empty, empty
    for p in df["admit_probability"]:
        PREDICTED_PROB.observe(p)
    view = pd.DataFrame(
        {
            "University": df["university"],
            "State": df["state"],
            "Type": df["control"].str.replace("Private nonprofit", "Private")
            + " "
            + df["research_class"],
            "Chance": _pct(df["admit_probability"]),
            "Out-of-state tuition": df["tuition_out_of_state"].map(
                lambda v: f"${v:,.0f}" if pd.notna(v) else "n/a"
            ),
        }
    )
    groups = {c: view[df["category"] == c] for c in ["Reach", "Target", "Safer"]}
    groups["Reach"] = groups["Reach"].iloc[::-1]  # closest-to-target reaches first
    counts = {c: len(g) for c, g in groups.items()}
    summary = (
        f"**{len(df)} schools** offer graduate study in this field and match your filters: "
        f"{counts['Reach']} reach (under {REACH_BELOW:.0%}), {counts['Target']} target, "
        f"{counts['Safer']} safer (over {SAFE_ABOVE:.0%})."
    )
    return summary, groups["Reach"].head(25), groups["Target"], groups["Safer"].head(25)


def explain(unitid, *profile_args):
    UI_ACTIONS.labels("explain").inc()
    if unitid is None:
        raise gr.Error("Pick a university.")
    try:
        result = get_service().predict(_profile(*profile_args), int(unitid))
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    PREDICTED_PROB.observe(result["admit_probability"])
    req = result["requirements"]
    note = (
        ""
        if result["offers_field"]
        else (
            "\n\n> This school does not award a graduate degree in your chosen field, so treat the "
            "estimate with extra caution."
        )
    )
    text = (
        f"### {result['university']} ({result['state']})\n"
        f"## {result['admit_probability']:.0%} estimated chance · {result['category']}\n"
        f"Typical GRE {req['typical_gre']} · GPA floor {req['min_gpa']} · "
        f"TOEFL {req['min_toefl']} / IELTS {req['min_ielts']} "
        f"(*{req['source']}*){note}"
    )
    factors = pd.DataFrame(result["factors"])
    factors["direction"] = factors["impact"].map(
        lambda v: "Raises chance" if v > 0 else "Lowers chance"
    )
    return text, factors


def search(query, use_profile, *profile_args):
    UI_ACTIONS.labels("search").inc()
    try:
        profile = _profile(*profile_args) if use_profile else None
        df = get_service().search_programs(query, profile)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    if df.empty:
        return pd.DataFrame(columns=["University", "Program"])
    out = pd.DataFrame(
        {
            "University": df["university"],
            "State": df["state"],
            "Program": df["program"],
            "Credential": df["credential"],
            "Match": df["match"],
        }
    )
    if "admit_probability" in df:
        out["Chance"] = _pct(df["admit_probability"])
        out["Category"] = df["category"]
    return out


def save_feedback(rating, comment):
    if not rating:
        raise gr.Error("Choose helpful or not helpful first.")
    FEEDBACK.labels(rating).inc()
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rating": rating,
        "comment": (comment or "").strip()[:2000],
    }
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return "Thanks, your feedback was saved.", None, ""


def build_ui() -> gr.Blocks:
    service = get_service()
    states = sorted(service.universities["state"].unique())

    with gr.Blocks(title="Admit-Guide", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Admit-Guide\nGraduate admission chances at 270 US research universities.")
        gr.Markdown(DISCLAIMER)

        with gr.Accordion("Your profile", open=True):
            with gr.Row():
                gre = gr.Slider(260, 340, value=315, step=1, label="GRE total")
                gpa = gr.Slider(2.0, 4.0, value=3.5, step=0.01, label="GPA (4.0 scale)")
                field = gr.Dropdown(
                    FIELDS, value="Computer Science", label="Field you're applying to"
                )
            with gr.Row():
                intl = gr.Checkbox(label="International applicant (English test needed)")
                english_test = gr.Radio(["TOEFL", "IELTS"], value="TOEFL", label="English test")
                english_score = gr.Number(
                    None, label="Score (TOEFL 0-120 or IELTS 0-9)", minimum=0, maximum=120
                )
            with gr.Row():
                pubs = gr.Number(0, label="Publications", minimum=0, maximum=20, precision=0)
                months = gr.Number(
                    0, label="Research experience (months)", minimum=0, maximum=120, precision=0
                )
                work = gr.Number(0, label="Work experience (years)", minimum=0, maximum=40)
            with gr.Row():
                sop = gr.Slider(1, 5, value=3, step=1, label="Statement of purpose (self-rated)")
                lor = gr.Slider(1, 5, value=3, step=1, label="Recommendation letters (self-rated)")
                tier = gr.Slider(
                    1, 5, value=3, step=1, label="Undergrad institution selectivity (1-5)"
                )
        profile_inputs = [
            gre,
            gpa,
            field,
            intl,
            english_test,
            english_score,
            pubs,
            months,
            work,
            sop,
            lor,
            tier,
        ]

        with gr.Tab("My school list"):
            with gr.Row():
                state_filter = gr.Dropdown(states, multiselect=True, label="States (optional)")
                control = gr.Radio(
                    ["Any", "Public", "Private nonprofit"], value="Any", label="Type"
                )
                max_tuition = gr.Number(
                    None, label="Max out-of-state tuition, $ (optional)", minimum=0
                )
            go = gr.Button("Find my reach, target and safer schools", variant="primary")
            summary = gr.Markdown()
            gr.Markdown("#### Reach: worth a shot")
            reach = gr.Dataframe(interactive=False, wrap=True, max_height=320)
            gr.Markdown("#### Target: a realistic match")
            target = gr.Dataframe(interactive=False, wrap=True, max_height=320)
            gr.Markdown("#### Safer: likely admits")
            safer = gr.Dataframe(interactive=False, wrap=True, max_height=320)
            go.click(
                recommend,
                profile_inputs + [state_filter, control, max_tuition],
                [summary, reach, target, safer],
            )

        with gr.Tab("One school, explained"):
            school = gr.Dropdown(service.school_options(), label="University", filterable=True)
            explain_btn = gr.Button("Estimate and explain", variant="primary")
            verdict = gr.Markdown()
            factors = gr.BarPlot(
                x="factor",
                y="impact",
                color="direction",
                label="What moved your chance",
                x_title="",
                y_title="Effect on log-odds",
                sort="-y",
                height=320,
            )
            explain_btn.click(explain, [school] + profile_inputs, [verdict, factors])

        with gr.Tab("Find programs"):
            query = gr.Textbox(
                label="What do you want to study?",
                placeholder="e.g. machine learning, biomedical engineering, public health",
            )
            use_profile = gr.Checkbox(True, label="Show my admit chance for each result")
            search_btn = gr.Button("Search", variant="primary")
            results = gr.Dataframe(interactive=False, wrap=True)
            search_btn.click(search, [query, use_profile] + profile_inputs, results)
            query.submit(search, [query, use_profile] + profile_inputs, results)

        with gr.Accordion("Was this useful?", open=False):
            rating = gr.Radio(["helpful", "not helpful"], label="Rating")
            comment = gr.Textbox(label="Comment (optional, no personal details please)", lines=2)
            send = gr.Button("Send feedback")
            thanks = gr.Markdown()
            send.click(save_feedback, [rating, comment], [thanks, rating, comment])

    return demo
