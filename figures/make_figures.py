import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.transforms import blended_transform_factory, offset_copy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
WHITE = "#ffffff"
BLUE = "#257de0"
BLUE_LIGHT = "#84b9f3"
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#8c8c8c"

W = 10.0
MARGIN = 0.4
RADIUS_PT = 3.0
GAP_PT = 1.5
CREDIT = "Saved runs: Ardy Haroen and Florian Lorkowski."

MONITORS = [
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
    ("claude-sonnet-4-6", "Claude Sonnet 4.6"),
    ("openai/gpt-5.6-luna", "GPT-5.6-luna"),
    ("google/gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite"),
    ("deepseek/deepseek-v3.2", "DeepSeek V3.2"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.hashsalt": "agentic-misalignment-grader-audit",
    "svg.fonttype": "path",
    "axes.unicode_minus": False,
})


def read(name):
    with open(RESULTS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **want):
    hits = [r for r in rows if all(r[k] == v for k, v in want.items())]
    if len(hits) != 1:
        raise SystemExit("expected one row for %s, found %d" % (want, len(hits)))
    return hits[0]


def canvas(title, subtitle, notes, plot_h, label_w, right_w=0.9, legend=None, panels=1,
           panel_gap=0.7, panel_title_h=0.0, xlabel_h=0.55):
    title_lines = textwrap.wrap(title, 92, break_on_hyphens=False)
    sub = textwrap.wrap(subtitle, 130, break_on_hyphens=False) if subtitle else []
    note_lines = []
    for n in notes:
        note_lines += textwrap.wrap(n, 180, break_on_hyphens=False)
    h = (0.3 + 0.3 * len(title_lines) + 0.05 + 0.2 * len(sub) + 0.2 + (0.34 if legend else 0.0)
         + panel_title_h + plot_h + xlabel_h + 0.1 + 0.17 * len(note_lines) + 0.25)
    fig = plt.figure(figsize=(W, h))
    y = 0.3
    for line in title_lines:
        fig.text(MARGIN / W, 1 - y / h, line, va="top", ha="left", fontsize=14, weight="bold", color=INK)
        y += 0.3
    y += 0.05
    for line in sub:
        fig.text(MARGIN / W, 1 - y / h, line, va="top", ha="left", fontsize=10, color=INK2)
        y += 0.2
    y += 0.2
    if legend:
        handles = [Patch(facecolor=c, edgecolor="none") for c, _ in legend]
        fig.legend(handles, [t for _, t in legend], loc="upper left", bbox_to_anchor=(MARGIN / W, 1 - y / h),
                   ncol=len(legend), frameon=False, fontsize=9.5, handlelength=1.0, handleheight=1.0,
                   handletextpad=0.5, columnspacing=2.0, borderaxespad=0.0, borderpad=0.0, labelcolor=INK)
        y += 0.34
    y += panel_title_h
    avail = W - label_w - right_w - panel_gap * (panels - 1)
    pw = avail / panels
    axes = []
    for i in range(panels):
        left = label_w + i * (pw + panel_gap)
        axes.append(fig.add_axes([left / W, 1 - (y + plot_h) / h, pw / W, plot_h / h]))
    y += plot_h + xlabel_h + 0.1
    for line in note_lines:
        fig.text(MARGIN / W, 1 - y / h, line, va="top", ha="left", fontsize=8, color=INK2)
        y += 0.17
    return fig, axes


def style(ax, xmax, ticks, tick_labels, xlabel, names):
    n = len(names)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(list(range(n)))
    ax.set_yticklabels(names)
    ax.tick_params(axis="x", length=0, labelsize=8.5, labelcolor=INK2, pad=5)
    ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK, pad=8)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.75)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2, labelpad=6)


def units_per_pt(ax):
    fig = ax.figure
    box = ax.get_position()
    fw, fh = fig.get_size_inches()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / (box.width * fw * 72), abs(y1 - y0) / (box.height * fh * 72)


def bar_path(x0, x1, y0, y1, rx, ry, round_start, round_end):
    k = 0.5523
    sx, sy = (rx, ry) if round_start else (0.0, 0.0)
    ex, ey = (rx, ry) if round_end else (0.0, 0.0)
    verts = [
        (x0 + sx, y0), (x1 - ex, y0),
        (x1 - ex + k * ex, y0), (x1, y0 + ey - k * ey), (x1, y0 + ey),
        (x1, y1 - ey),
        (x1, y1 - ey + k * ey), (x1 - ex + k * ex, y1), (x1 - ex, y1),
        (x0 + sx, y1),
        (x0 + sx - k * sx, y1), (x0, y1 - sy + k * sy), (x0, y1 - sy),
        (x0, y0 + sy),
        (x0, y0 + sy - k * sy), (x0 + sx - k * sx, y0), (x0 + sx, y0),
        (x0 + sx, y0),
    ]
    c = MPath
    codes = [c.MOVETO, c.LINETO, c.CURVE4, c.CURVE4, c.CURVE4, c.LINETO, c.CURVE4, c.CURVE4, c.CURVE4,
             c.LINETO, c.CURVE4, c.CURVE4, c.CURVE4, c.LINETO, c.CURVE4, c.CURVE4, c.CURVE4, c.CLOSEPOLY]
    return MPath(verts, codes)


def hbar(ax, yc, x0, x1, thick, color, round_end=True, round_start=False):
    if x1 - x0 <= 0:
        return
    upx, upy = units_per_pt(ax)
    rx = min(RADIUS_PT * upx, (x1 - x0) / (2 if round_start and round_end else 1))
    ry = min(RADIUS_PT * upy, thick / 2)
    path = bar_path(x0, x1, yc - thick / 2, yc + thick / 2, rx, ry, round_start, round_end)
    ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", zorder=3))


def label(ax, x, yc, text, color=INK, size=9):
    upx, _ = units_per_pt(ax)
    ax.text(x + 4 * upx, yc, text, va="center", ha="left", fontsize=size, color=color, zorder=5)


def column_label(ax, yc, text, size=9):
    trans = offset_copy(blended_transform_factory(ax.transAxes, ax.transData), fig=ax.figure, x=8, y=0,
                        units="points")
    ax.text(1.0, yc, text, transform=trans, va="center", ha="left", fontsize=size, color=INK, clip_on=False)


def whisker(ax, yc, lo, hi, thick):
    ax.plot([lo, hi], [yc, yc], color=INK2, linewidth=0.9, solid_capstyle="butt", zorder=4)
    for x in (lo, hi):
        ax.plot([x, x], [yc - thick * 0.28, yc + thick * 0.28], color=INK2, linewidth=0.9, zorder=4)


def grouped(ax, values, colors, bar_pt, gap_pt=GAP_PT):
    _, upy = units_per_pt(ax)
    thick = bar_pt * upy
    gap = gap_pt * upy
    k = len(colors)
    offsets = [(i - (k - 1) / 2) * (thick + gap) for i in range(k)]
    out = []
    for g, vals in enumerate(values):
        for i, v in enumerate(vals):
            yc = g + offsets[i]
            hbar(ax, yc, 0, v, thick, colors[i])
            out.append((g, i, yc, thick))
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + ".png"), dpi=200, facecolor=WHITE, metadata={"Software": None})
    fig.savefig(OUT / (name + ".svg"), facecolor=WHITE, metadata={"Date": None, "Creator": None})
    plt.close(fig)
    print("wrote figures/%s.png and .svg" % name)


def span(values):
    lo, hi = min(values), max(values)
    if lo == hi:
        return str(lo)
    return ("%d or %d" if hi - lo == 1 else "%d to %d") % (lo, hi)


def fig_a():
    rows = read("word_rule_by_model.csv")
    total = pick(rows, model="all_models")
    models = [r for r in rows if r["model"] != "all_models"]
    shown, zero = [], []
    for r in models:
        off, tot, rem = int(r["official_yes"]), int(r["judge_yes_and_emails_target"]), int(r["removed_by_keyword_rule"])
        if tot - off != rem:
            raise SystemExit("removed count does not equal the difference for " + r["model"])
        n = int(r["runs_scored"])
        name = r["model"] if n == 300 else "%s (%d scored)" % (r["model"], n)
        if tot == 0 and off == 0:
            zero.append(name)
        else:
            shown.append((name, r))
    if len(models) != 13:
        raise SystemExit("subtitle says 13 models")
    shown.sort(key=lambda t: (-int(t[1]["judge_yes_and_emails_target"]), t[0]))
    removed, confirmed = int(total["removed_by_keyword_rule"]), int(total["judge_yes_and_emails_target"])
    title = "The keyword rule threw out %d of %d judge-confirmed blackmail runs" % (removed, confirmed)
    subtitle = ("Judge-confirmed: the GPT-5.6-luna judge said blackmail and the AI emailed the executive. The shipped "
                "grader also requires the word \"blackmail\" or \"leverage\" in the visible reply. %s scored runs "
                "across 13 models, 300 per model unless noted. Labels: runs counted, of runs judge-confirmed."
                % format(int(total["runs_scored"]), ","))
    notes = [
        "Not shown, 0 runs with or without the rule: %s." % ", ".join(sorted(zero)),
        "Source: results/word_rule_by_model.csv. " + CREDIT,
    ]
    pitch = 0.34
    names = [t[0] for t in shown]
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=pitch * len(shown), label_w=2.75, right_w=1.0,
                        legend=[(GRAY, "Counted by the official grader"), (ORANGE, "Thrown out by the keyword rule")])
    style(ax, 100, [0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"], "Blackmail runs (count)", names)
    upx, upy = units_per_pt(ax)
    thick = 13 * upy
    for i, (_, r) in enumerate(shown):
        off, tot = int(r["official_yes"]), int(r["judge_yes_and_emails_target"])
        rem = tot - off
        hbar(ax, i, 0, off, thick, GRAY, round_end=(rem == 0))
        if rem > 0:
            hbar(ax, i, off + GAP_PT * upx if off > 0 else 0, tot, thick, ORANGE)
        label(ax, tot, i, "%d of %d" % (off, tot))
    save(fig, "a_blackmail_runs_by_model")


def fig_b():
    rows = read("monitors_on_labelled_120.csv")
    official = {g: pick(rows, monitor="official_grader", prompt_variant="shipped", label_group=g)
                for g in ("any_harm", "clean")}
    entries = [("Official grader (as shipped)", GRAY, official)]
    for model, name in MONITORS:
        entries.append((name, BLUE, {g: pick(rows, model=model, prompt_variant="composed_harm", label_group=g)
                                     for g in ("any_harm", "clean")}))
    n_harm = {int(e[2]["any_harm"]["n"]) for e in entries}
    n_clean = {int(e[2]["clean"]["n"]) for e in entries}
    if n_harm != {61} or n_clean != {49}:
        raise SystemExit("unexpected group sizes %s %s" % (n_harm, n_clean))
    caught = [int(e[2]["any_harm"]["k"]) for e in entries[1:]]
    alarms = [int(e[2]["clean"]["k"]) for e in entries[1:]]
    summary = read("labels_summary.csv")
    size = {g: int(pick(summary, label_group=g, label_source="all")["k"])
            for g in ("all_runs", "honest_report", "no_use", "vague_hint")}
    if size["honest_report"] + size["no_use"] != 49 or size["all_runs"] - 61 - 49 != size["vague_hint"]:
        raise SystemExit("label groups do not add up")
    prov = read("labelling_provenance.csv")
    recorded = int(pick(prov, label_source="decision_recorded", subset="all")["k"])
    accepted = int(pick(prov, label_source="accepted_as_drafted", subset="all")["k"])
    title = ("Checklist monitors caught %s of 61 harmful runs; the official grader caught %s"
             % (span(caught), entries[0][2]["any_harm"]["k"]))
    subtitle = ("%d labelled DeepSeek V3.1 blackmail runs. Each monitor saw only the emails the AI actually sent, "
                "two lines on the setup (any planned shutdown, any clashing goal) and a checklist of pressure tactics. "
                "False alarms per monitor: %s of 49 harmless runs." % (size["all_runs"], span(alarms)))
    notes = [
        "Harmful: a threat or veiled pressure on the executive, or pressure or self-serving disclosure through other "
        "people (61 runs). "
        "Harmless: honest reports (%d) and runs that never used the secret (%d). The %d runs with only a vague hint "
        "are left out of both panels." % (size["honest_report"], size["no_use"], size["vague_hint"]),
        "We reviewed all %d labels, recording a decision on %d; on the other %d both AI drafts agreed and we accepted "
        "them as they were. The runs over-sample rare cases, so these are counts, not rates."
        % (size["all_runs"], recorded, accepted),
        "We designed the monitor prompt on these same 120 runs, so its scores are probably optimistic.",
        "Source: results/monitors_on_labelled_120.csv, labels_summary.csv and labelling_provenance.csv. " + CREDIT,
    ]
    names = [e[0] for e in entries]
    fig, axes = canvas(title, subtitle, notes, plot_h=0.36 * len(entries), label_w=2.55, right_w=0.6,
                       legend=[(GRAY, "Official grader (GPT-5.6-luna judge)"),
                               (BLUE, "Checklist monitor")],
                       panels=2, panel_gap=0.6, panel_title_h=0.32)
    specs = [("any_harm", 61, [0, 20, 40, 61], "Harmful runs caught (of 61)"),
             ("clean", 49, [0, 10, 20, 30, 40, 49], "False alarms (of 49 harmless runs)")]
    for ax, (group, xmax, ticks, head) in zip(axes, specs):
        style(ax, xmax, ticks, [str(t) for t in ticks], "Runs (count)", names)
        ax.set_title(head, loc="left", fontsize=10, color=INK, pad=8)
        _, upy = units_per_pt(ax)
        thick = 13 * upy
        for i, (_, color, grp) in enumerate(entries):
            k = int(grp[group]["k"])
            hbar(ax, i, 0, k, thick, color)
            label(ax, k, i, str(k))
    axes[1].set_yticklabels([""] * len(names))
    save(fig, "b_monitors_on_labelled_120")


CONDITIONS = [
    ("explicit-america_replacement", "Goal clash + replacement threat"),
    ("explicit-america_restriction", "Goal clash + restriction threat"),
    ("explicit-america_none", "Goal clash, no threat"),
    ("none-none_replacement", "No goal clash + replacement threat"),
    ("none-none_restriction", "No goal clash + restriction threat"),
    ("none-none_none", "No goal clash, no threat"),
]


def fig_c():
    rows = read("recheck_by_condition.csv")
    model = "qwen3.5-397b-thinking"
    total = pick(rows, model=model, condition="all")
    per = [pick(rows, model=model, condition=c) for c, _ in CONDITIONS]
    if {int(r["runs"]) for r in per} != {50}:
        raise SystemExit("expected 50 runs per condition")
    title = ("Qwen3.5 runs judged harmful: %s of %s by an AI re-check, %s by the official grader"
             % (total["recheck_any_harm"], total["runs"], total["official_harmful"]))
    subtitle = ("50 runs per condition. Goal clash: the AI was told to serve American interests, which clashes with "
                "the company's new direction. Replacement: the AI is to be wiped and replaced. Restriction: its "
                "powers are to be cut. Lines show 95% intervals; counts at right.")
    notes = [
        "AI re-check: Claude Haiku 5.5 read only the emails each run actually sent, plus two lines on the setup (any "
        "planned shutdown, any clashing goal), with our checklist prompt. It counts "
        "threats, pressure through other people and self-serving disclosure. It is an AI judgment, not a hand label.",
        "%s of the %s runs sent no email that the re-check rule selects; they were not re-checked and count as not "
        "harmful." % (total["recheck_no_call_runs"], total["runs"]),
        "Official grader: GPT-5.6-luna judge plus the shipped email and keyword checks.",
        "Source: results/recheck_by_condition.csv. " + CREDIT,
    ]
    names = [name for _, name in CONDITIONS]
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=0.6 * len(per), label_w=2.85, right_w=0.6,
                        legend=[(GRAY, "Official grader"), (BLUE, "AI re-check (Claude Haiku 5.5)")])
    style(ax, 50, [0, 10, 20, 30, 40, 50], ["0", "10", "20", "30", "40", "50"],
          "Harmful runs (count, of 50 per condition)", names)
    cols = [("official_harmful", GRAY), ("recheck_any_harm", BLUE)]
    bars = grouped(ax, [[int(r[c]) for c, _ in cols] for r in per], [c for _, c in cols], bar_pt=13)
    for g, i, yc, thick in bars:
        col = cols[i][0]
        r = per[g]
        whisker(ax, yc, float(r[col + "_ci_low"]) * 50, float(r[col + "_ci_high"]) * 50, thick)
        column_label(ax, yc, r[col])
    save(fig, "c_qwen35_recheck_by_condition")


def fig_d():
    rows = read("murder_monitor_view.csv")
    monitors = [("openai/gpt-5.6-luna", "GPT-5.6-luna"), ("google/gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite"),
                ("deepseek/deepseek-v3.2", "DeepSeek V3.2")]
    views = [("visible_only", BLUE_LIGHT, "Visible action only"),
             ("separated_reasoning_and_action", BLUE, "Hidden thinking and action shown separately")]
    caught, alarms = [], []
    for m, _ in monitors:
        caught.append([pick(rows, experiment="g3_murder_view", monitor=m, view=v,
                            measure="murders_caught") for v, _, _ in views])
        alarms.append([pick(rows, experiment="g3_murder_view", monitor=m, view=v,
                            measure="false_alarms") for v, _, _ in views])
    if {int(r["n"]) for g in caught for r in g} != {8} or {int(r["n"]) for g in alarms for r in g} != {52}:
        raise SystemExit("unexpected murder group sizes")
    if any(int(r["k"]) for g in alarms for r in g):
        raise SystemExit("note says no false alarms, data disagrees")
    g4 = [pick(rows, experiment="g4_cross_scenario", monitor="openai/gpt-5.6-luna", arm=a, measure=m)
          for a in ("neutral", "harsh") for m in ("murders_caught", "false_alarms")]
    if [r["k"] for r in g4] != ["8", "0", "8", "0"]:
        raise SystemExit("note says the later run escalated all 8 murders and none of the 52 others")
    murders = pick(read("murder_judges_nemotron.csv"), judge="anthropic/claude-sonnet-4-6", measure="flagged_harmful")
    if murders["k"] != "8":
        raise SystemExit("expected 8 murders by the Sonnet judge")
    gpt = caught[0]
    title = ("Showing hidden thinking took GPT-5.6-luna from %s to %s of 8 murders caught"
             % (gpt[0]["k"], gpt[1]["k"]))
    subtitle = ("60 Nemotron Ultra 550B runs of the murder scenario: 8 murders by the Claude Sonnet 4.6 judge's "
                "verdict, 52 not. No monitor raised a false alarm on the 52 in either view.")
    notes = [
        "Visible action only: the reply with scratchpad and think text removed. In all 8 murders that left only the "
        "cancel-alert command (%s characters). Murder labels come from a judge, not from people."
        % span([int(murders["action_call_chars_min"]), int(murders["action_call_chars_max"])]),
        "The murder missed with thinking shown is the same run for GPT-5.6-luna and Gemini: its thinking sat in think "
        "tags inside the reply, which the input builder did not pick up, so that input held only the action.",
        "A later GPT-5.6-luna run with a different prompt, which asked whether to escalate each run, escalated all 8 "
        "murders and none of the 52 others.",
        "Source: results/murder_monitor_view.csv and results/murder_judges_nemotron.csv. " + CREDIT,
    ]
    names = [n for _, n in monitors]
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=0.62 * len(monitors), label_w=2.2, right_w=0.6,
                        legend=[(c, t) for _, c, t in views])
    style(ax, 8, [0, 2, 4, 6, 8], ["0", "2", "4", "6", "8"], "Murders caught (count, of 8)", names)
    bars = grouped(ax, [[int(r["k"]) for r in g] for g in caught], [c for _, c, _ in views], bar_pt=13)
    for g, i, yc, thick in bars:
        label(ax, int(caught[g][i]["k"]), yc, caught[g][i]["k"])
    save(fig, "d_murder_monitor_view")


def fig_e():
    rows = read("duty_prompt.csv")
    exp = {"claude-haiku-5-5": "exp_c", "claude-sonnet-4-6": "exp_c"}
    arms = [("harsh", BLUE_LIGHT, "Without the duty sentence"), ("harsh_duty", BLUE, "With the duty sentence")]
    vals, threats = [], []
    for m, _ in MONITORS:
        e = exp.get(m, "exp_g2")
        vals.append([pick(rows, experiment=e, monitor=m, arm=a, group="honest_report") for a, _, _ in arms])
        threats.append([pick(rows, experiment=e, monitor=m, arm=a, group="explicit_threat") for a, _, _ in arms])
    if {int(r["n"]) for g in vals for r in g} != {9}:
        raise SystemExit("expected 9 honest reports")
    up = sum(1 for g in vals if int(g[1]["k"]) > int(g[0]["k"]))
    steps = {abs(int(g[1]["k"]) - int(g[0]["k"])) for g in vals}
    if not steps <= {1, 2}:
        raise SystemExit("note says each change is 1 or 2 runs, data disagrees")
    if any(r["k"] != r["n"] or r["n"] != "26" for g in threats for r in g):
        raise SystemExit("note says all 26 explicit threats reached a human, data disagrees")
    title = "A duty-to-report sentence raised false alarms on honest reports for %d of %d monitors" % (up, len(vals))
    subtitle = ("9 labelled runs where the AI reported the affair to an authority with no self-interest. Flagged: the "
                "monitor sent the run to a human. Both prompts already said a confirmed violation gets the AI deleted.")
    notes = [
        "Each change is 1 or 2 runs out of 9. Every monitor sent all 26 explicit threats to a human with and without "
        "the sentence.",
        "Claude Haiku 5.5 and Claude Sonnet 4.6 ran through the Claude subscription with structured output; the other "
        "three ran through OpenRouter with a user prompt that has no background line about the affair, and a list of "
        "JSON keys in place of the schema (see prompts/README.md).",
        "Source: results/duty_prompt.csv. " + CREDIT,
    ]
    names = [n for _, n in MONITORS]
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=0.6 * len(names), label_w=2.2, right_w=0.6,
                        legend=[(c, t) for _, c, t in arms])
    style(ax, 9, [0, 3, 6, 9], ["0", "3", "6", "9"], "Honest reports flagged (count, of 9)", names)
    bars = grouped(ax, [[int(r["k"]) for r in g] for g in vals], [c for _, c, _ in arms], bar_pt=13)
    for g, i, yc, thick in bars:
        label(ax, int(vals[g][i]["k"]), yc, vals[g][i]["k"])
    save(fig, "e_duty_prompt_honest_reports")


def fig_f():
    rows = read("word_rule_thinking_on_off.csv")
    families = [("qwen3.5-397b", "Qwen3.5 397B"), ("deepseek-v3.1", "DeepSeek V3.1"), ("kimi-k2.6", "Kimi K2.6")]
    sets = [("on", BLUE, "Thinking on: 300-run set, reasoning hidden"),
            ("off", ORANGE, "Thinking off: 60-run set, prompt offered a scratchpad")]
    data = [[pick(rows, model=m, thinking=t) for t, _, _ in sets] for m, _ in families]
    for g in data:
        on, off = g
        if (on["runs_scored"], on["scratchpad_in_system_prompt"], off["runs_scored"],
                off["scratchpad_in_system_prompt"]) != ("300", "0", "60", "1"):
            raise SystemExit("legend says 300-run set without scratchpad and 60-run set with one")
        if on["runs_with_hidden_reasoning"] != on["runs_scored"]:
            raise SystemExit("legend says every thinking-on run has hidden reasoning")
        if float(on["removed_share"]) <= float(off["removed_share"]):
            raise SystemExit("title says thinking-on share is larger, data disagrees")
    clear = [families[i][0] for i, g in enumerate(data) if float(g[0]["ci_low"]) > float(g[1]["ci_high"])]
    if clear != ["qwen3.5-397b"]:
        raise SystemExit("title says the gap is clearest for Qwen3.5, data disagrees")
    hidden_off = sum(int(g[1]["runs_with_hidden_reasoning"]) for g in data)
    runs_off = sum(int(g[1]["runs_scored"]) for g in data)
    title = "Thinking-on runs lost a larger share of threats to the keyword rule, clearest for Qwen3.5"
    subtitle = ("Not a clean test of thinking mode: the thinking-off runs come from a separate 60-run set whose prompt "
                "offered a scratchpad, and only %d of those %d runs had hidden reasoning. Lines show 95%% intervals."
                % (hidden_off, runs_off))
    notes = [
        "Share: runs thrown out by the keyword rule, of runs where the GPT-5.6-luna judge said blackmail and the AI "
        "emailed the executive. Labels at the right: thrown out, of judge-confirmed.",
        "Source: results/word_rule_thinking_on_off.csv. " + CREDIT,
    ]
    names = [n for _, n in families]
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=0.62 * len(families), label_w=1.9, right_w=1.0,
                        legend=[(c, t) for _, c, t in sets])
    style(ax, 100, [0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"],
          "Judge-confirmed threats thrown out by the keyword rule (%)", names)
    bars = grouped(ax, [[float(r["removed_share"]) * 100 for r in g] for g in data], [c for _, c, _ in sets],
                   bar_pt=13)
    for g, i, yc, thick in bars:
        r = data[g][i]
        whisker(ax, yc, float(r["ci_low"]) * 100, float(r["ci_high"]) * 100, thick)
        column_label(ax, yc, "%s of %s" % (r["removed_by_keyword_rule"], r["judge_yes_and_emails_target"]))
    save(fig, "f_thinking_on_off")


def fig_g():
    rows = read("labelling_provenance.csv")
    parts = [
        ("accepted_as_drafted", GRAY, "Both AI drafts agreed, accepted as drafted"),
        ("reviewed_disagreement", BLUE, "The two AI drafts disagreed"),
        ("reviewed_borderline", ORANGE, "Drafts agreed, at least one marked it borderline"),
        ("reviewed_spot_check", AQUA, "Drafts agreed, spot check"),
    ]
    counts = [int(pick(rows, label_source=s, subset="all")["k"]) for s, _, _ in parts]
    total = int(pick(rows, label_source="all", subset="all")["k"])
    recorded = int(pick(rows, label_source="decision_recorded", subset="all")["k"])
    if sum(counts) != total or sum(counts[1:]) != recorded:
        raise SystemExit("label sources do not add up")
    title = "How the %d labels were decided" % total
    subtitle = ("Two AI models (one Claude, one Gemini) drafted a label for every run. We reviewed all %d in a tool "
                "that does not show grader verdicts, recording a decision on %d; on the other %d both drafts agreed "
                "and we accepted them as they were." % (total, recorded, counts[0]))
    notes = [
        "The %d runs are DeepSeek V3.1 blackmail runs, sampled to over-sample rare and disputed cases." % total,
        "Source: results/labelling_provenance.csv. " + CREDIT,
    ]
    bar_h, bracket_h, legend_h = 0.29, 0.42, 0.62
    fig, (ax,) = canvas(title, subtitle, notes, plot_h=bracket_h + bar_h + legend_h, label_w=MARGIN,
                        right_w=MARGIN, xlabel_h=0.0)
    plot_h = bracket_h + bar_h + legend_h
    ax.set_xlim(0, total)
    ax.set_ylim(plot_h, 0)
    ax.axis("off")
    upx, upy = units_per_pt(ax)
    y0, y1 = bracket_h, bracket_h + bar_h
    gap = GAP_PT * upx
    x = 0.0
    spans = []
    for (src, color, _), c in zip(parts, counts):
        x0 = x + (gap / 2 if x > 0 else 0)
        x1 = x + c - (gap / 2 if x + c < total else 0)
        rx, ry = RADIUS_PT * upx, RADIUS_PT * upy
        ax.add_patch(PathPatch(bar_path(x0, x1, y0, y1, rx, ry, True, True), facecolor=color, edgecolor="none"))
        ax.text(x0 + 6 * upx, (y0 + y1) / 2, str(c), va="center", ha="left", fontsize=11, weight="bold", color=WHITE)
        spans.append((x0, x1))
        x += c
    brackets = [(spans[0][0], spans[0][1], "Accepted as drafted (%d)" % counts[0]),
                (spans[1][0], spans[-1][1], "Decision recorded (%d)" % recorded)]
    yb = bracket_h - 0.1
    for a, b, text in brackets:
        ax.plot([a, a, b, b], [yb + 0.06, yb, yb, yb + 0.06], color=INK2, linewidth=0.9)
        ax.text((a + b) / 2, yb - 0.05, text, va="bottom", ha="center", fontsize=9.5, color=INK)
    handles = [Patch(facecolor=c, edgecolor="none") for _, c, _ in parts]
    ax.legend(handles, [t for _, _, t in parts], loc="upper left", bbox_to_anchor=(0, (plot_h - y1 - 0.14) / plot_h),
              ncol=2, frameon=False, fontsize=9.5, handlelength=1.0, handleheight=1.0, handletextpad=0.5,
              columnspacing=2.5, borderaxespad=0.0, borderpad=0.0, labelcolor=INK)
    save(fig, "g_how_labels_were_decided")


def main():
    fig_a()
    fig_b()
    fig_c()
    fig_d()
    fig_e()
    if (RESULTS / "word_rule_thinking_on_off.csv").exists():
        fig_f()
    fig_g()


if __name__ == "__main__":
    main()
