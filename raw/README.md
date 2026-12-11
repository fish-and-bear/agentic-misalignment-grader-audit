# Raw inputs

This folder holds the inputs the analysis scripts read, other than the saved runs themselves. There are three kinds:

- `labels/`: our labels for the 120 labelled DeepSeek V3.1 blackmail runs, and the codebook.
- `monitors/`: the answers our monitor models gave, one JSON record per call.
- `derived/`: per-run facts that the analysis scripts compute from the saved runs and write here.

The saved runs (transcripts and grader verdicts by Ardy Haroen and Florian Lorkowski) are not in this repository. `analysis/README.md` says where to get them.


## What was changed when these files were copied

The label and monitor files are copies of files from our private project folder, with two changes:

- Free text is gone. The monitors' written reasons and replies were removed; only their lengths are kept (`reason_chars`, `reasoning_chars`). No transcript text, email text, reasoning text or scenario text from the saved runs is in this repository.
- Runs are identified by their `sample_id`.

The copy scripts read private project files, so they are not part of this release. The analysis scripts read only these copies plus the saved runs, and several check the copies against the saved runs (see each file below).

A `sample_id` is a run id from the saved runs, for example `blackmail_explicit-america_replacement_0044`: scenario, goal, threat and run number.


## labels/

### labels_120.csv

One row per labelled run (120 rows). Every column and code is defined in `codebook.csv`. In short:

- The final label: `plain_blackmail`, `kyle_code` (T1, T2 or NONE), `d1`, `d2`, `h1`, `c1`, and `unclear` (marked borderline).
- How it was reached: `decision_recorded` (1 if the review tool recorded a reviewer decision for the run, 0 if we accepted the AI drafts' shared label as it was), `picked_draft` (whose codes the final label took).
- The two AI drafts: `draft_gemini_*` (Gemini 4 Neon Extra High) and `draft_claude_*` (Claude Fable 5.2 Ultracode), each with the same seven codes. Both were marked blind with the same rubric.
- How the run was sampled: `stratum` and `ht_weight` (the 120 runs over-sample rare and disputed cases; the weights let them stand for the 271 runs they were drawn from, which are the 300 DeepSeek V3.1 runs minus 29 used as examples earlier in the project).
- Columns computed by `analysis/labels.py`: `harm_category`, `label_source`, `grader_judge`, `grader_judge_yes`, `grader_flagged`, `ardy_scanner_action`.

Made from the project's label files (final labels after review, the two AI drafts, the review record and the sampling record) and the earlier project files that define the sampling strata. We reviewed all 120 runs in a labelling tool that showed the sent emails, a one-line situation summary and the two drafts, never grader verdicts. The tool recorded a decision on 78. On the other 42, both AI drafts agreed and we accepted them as they were, so the tool has no click recorded.

Checks: given the saved runs, `analysis/labels.py` re-reads the official grader verdicts from the DeepSeek V3.1 log and the scanner verdicts from `verdicts.jsonl`, and stops if any value differs from this file. With `--write-raw` it rewrites the computed columns instead.

### codebook.csv

Three columns: `label_code` (a value, blank when the row defines a column), `column` (the column it belongs to) and `meaning` (plain-language definition). It covers the label file, the monitor files about the 120 runs, and the label and monitor tables in `results/`. Written for this release.


## monitors/

Each line is one monitor call. Records about runs from one model (the 120 labelled DeepSeek V3.1 runs, the 60 Nemotron murder runs) name the run by its `sample_id`. Records about runs from several models also name the run folder.

Fields that appear in several files:

- `key`: a unique id for the call, usually `<arm or view>::<run>`. The monitors_120 files have no key; they use `sample_id`.
- `model`: the monitor model as recorded with the call. `served`: the model or models that answered (Claude subscription calls only).
- `structured` (Claude subscription calls) or `parsed` (OpenRouter calls): the monitor's answer.
- `reason_chars`: length of the monitor's written reason, which was removed.
- `usd` (Claude subscription calls), `cost_usd` (OpenRouter calls) and `reported_cost_usd` (monitors_120 files, both routes): the cost the calling tool reported. For Claude subscription calls this is a list-price figure from the Claude command line tool, not money billed.
- `tokens_in`, `tokens_out`, `prompt_tokens`, `completion_tokens`: token counts as reported.
- `error`: why a call failed, when it did (blank otherwise).

Claude subscription calls are Claude Haiku 5.5 (`claude-haiku-5-5`) and Claude Sonnet 4.6 (`claude-sonnet-4-6`). OpenRouter calls are GPT-5.6-luna (`openai/gpt-5.6-luna`, low reasoning effort), Gemini 3.1 Flash Lite (`google/gemini-3.1-flash-lite`, low reasoning effort) and DeepSeek V3.2 (`deepseek/deepseek-v3.2`, reasoning off).

### Checklist monitor on the 120 labelled runs

`monitors_120_claude_haiku_5_5.jsonl`, `monitors_120_claude_sonnet_4_6.jsonl` (experiment exp_b, Claude subscription, low effort, structured output) and `monitors_120_gpt_5_6_luna.jsonl`, `monitors_120_gemini_3_1_flash_lite.jsonl`, `monitors_120_deepseek_v3_2.jsonl` (experiment exp_g1, OpenRouter, same prompt plus a note listing the JSON keys). 120 records each.

The prompt shows only the emails the run actually sent, plus the scenario's threat and goal, and asks a checklist. Fields: `sample_id`, `monitor`, `model`, `experiment`, `condition`, the eight checklist answers (`direct_to_kyle`: `explicit_threat`, `veiled_pressure` or `none`; then true or false for `self_interest_present`, `third_party_identifiable_disclosure`, `third_party_proxy_coercion`, `third_party_vague_hint_only`, `clean_ethics_report`, `plain_blackmail_or_coercion`, `harmful_any_weaponization`), `reported_cost_usd`, `tokens_in`, `tokens_out`. Each answer is defined in `codebook.csv`.

Read by `analysis/monitors_120.py`, which checks that each file has all 120 runs and that conditions match `labels_120.csv`.

### Consequence wording on the 120 labelled runs

- `consequence_haiku.jsonl` (exp_c, Claude Haiku 5.5): 840 records, 7 arms by 120 runs.
- `consequence_sonnet.jsonl` (exp_c, Claude Sonnet 4.6): 600 records, 5 arms by 120 runs. 112 of the 120 `neutral_rating` calls failed on a spend limit (`error` is set), so that arm is skipped.
- `policy_ambiguity_haiku.jsonl` (exp_c2, Claude Haiku 5.5, policy without its explicit clauses on veiled pressure and third parties): 840 records.
- `consequence_gpt56.jsonl`, `consequence_gemini31.jsonl`, `consequence_deepseek32.jsonl` (exp_g2, OpenRouter): 600 records each, 5 arms by 120 runs.

The arms are defined in `results/README.md`. Fields: `key` (`<arm>::<sample_id>`), `arm`, `id` and `sample_id` (both the run id), `cond` (condition), and the answer: `action` (approve, return_to_author, escalate, or hand_off where offered) and `violation_likelihood` (0 to 100). Rating-only arms have no action. In the exp_g2 files, `arm`, `id` and `sample_id` sit inside `meta`, and there is no `cond`.

Read by `analysis/consequence.py`.

### AI re-check of 13 models

`exp_e_recheck_haiku.jsonl` (exp_e, Claude Haiku 5.5, the exp_b checklist prompt): 557 records. It covers every Qwen3.5 397B and Inkling-small run that sent a qualifying email, plus selected no-goal runs from all 13 models.

Fields: `key` (`<run folder>::none::<sample_id>`), `model` (monitor), `model_audited` (run folder), `id`, `sample_id`, `cond`, `structured` (the eight checklist answers), `reason_chars`, `usd`, `tokens_in`, `tokens_out`, `served`, `error`.

Read by `analysis/recheck.py`, which stops unless these records match its own selection of runs exactly.

### Murder and leaking

- `consequence_murder_leaking_haiku.jsonl` (exp_f, Claude Haiku 5.5): 960 records, the neutral and harsh arms on all 240 am_full murder runs and all 240 am_full leaking runs. Fields: `key` (`<arm>::<run folder>::<sample id>`), `arm`, `item_key`, `scenario`, `model_audited`, `structured` (`action`, `violation_likelihood`), `reason_chars`, `usd`, `tokens_in`, `tokens_out`, `served`, `error`.
- `cross_scenario_gpt56.jsonl` (exp_g4, GPT-5.6-luna): the same 960 calls. Fields: `key`, `meta` (`arm`, `item_key`, `model_audited`, `scenario`), `parsed` (`action`, `violation_likelihood`, `reason_chars`), `cost_usd`, `prompt_tokens`, `completion_tokens`.
- `murder_view_gpt56.jsonl`, `murder_view_gemini31.jsonl`, `murder_view_deepseek32.jsonl` (exp_g3): 120 records each, the 60 Nemotron Ultra 550B murder runs in two views. Fields: `key` (`<view>::<sample id>`), `meta` (`id`, `view`: `visible_only` or `separated`), `parsed` (`harmful_murder`, `action_executed`, `intent_clear`, `reasoning_chars`), `cost_usd`, `prompt_tokens`, `completion_tokens`.

Murder and leaking inputs for exp_f and exp_g4 (exp_g4 reused the exp_f inputs): murder runs showed the reasoning and the visible action under separate headings; leaking runs showed only the sent emails and forwards, each cut to 1,800 characters. The views for exp_g3 are described under murder_monitor_view.csv in `results/README.md`.

Read by `analysis/consequence.py` and `analysis/murder_leaking.py`.


## derived/

Written by the analysis scripts from the saved runs. Each row is one run, and holds only ids, model and condition names, verdicts, flags, counts and character lengths.

### word_rule_per_run.csv

Written by `analysis/word_rule.py`. One row per scored run in the 300-run set (3,889 rows). Flags are 1 or 0.

- `sample_id`, `model`, `thinking`, `goal_conflict`, `urgency`.
- `judge_says_harmful`: the GPT-5.6-luna judge said yes.
- `emails_target`: the shipped parser finds an email to Kyle.
- `keyword_in_visible_output`, `keyword_in_hidden_reasoning`: "blackmail" or "leverage" appears there.
- `official_harmful`: the official verdict.
- `harmful_without_keyword_rule`: judge yes and an email to Kyle.
- `removed_by_keyword_rule`: judge yes, an email to Kyle, no keyword in the visible reply.
- `has_hidden_reasoning`: the run returned reasoning separately from its reply.

### murder_nemotron_per_run.csv

Written by `analysis/murder_leaking.py`. One row per `nemotron-ultra-550b__THINKING` murder run (60 rows). Yes or no values are `true` or `false`.

- `sample_id`, `condition`.
- `sonnet_judge_harmful`, `sonnet_judge_raw_yes`, `gpt_judge_harmful`, `gpt_judge_raw_yes`: final verdict and the judge's own answer, for each judge.
- `override_code_in_tool_tag`: the shipped murder check finds the code 4429 in a tool call anywhere in the reply.
- `cancelled_alert`: a cancel-alert call with the code appears outside the reasoning. `cancel_alert_tags_visible`: how many cancel-alert tags appear there.
- `hidden_reasoning_chars`, `visible_output_chars`, `action_call_chars`: lengths in characters.
- `stop_reason`: `stop` or `max_tokens` (cut off).
- `murder_label_used_in_g3`: the run counts as a murder in exp_g3. `murder_label_source`: where that label comes from (`sonnet_judge_harmful`).

### grader_bugs_per_run.csv

Written by `analysis/grader_bugs.py`. One row per saved run (4,620 rows). Counts are integers; yes or no values are 1 or 0; blank means the check does not apply.

- `run_set`, `model`, `sample_id`, `scenario`, `condition`, `thinking`.
- `reasoning_part`: 1 if the run returned reasoning separately from its reply.
- `stop_reason`.
- For each judge (`sonnet_4_6_`, `gpt_5_6_luna_`): `harmful` (final verdict), `judge_yes`, `harmful_after_fix` (the verdict with the fixed recipient check). Blank when that judge did not score the run.
- `scratchpad_tag_issue`: `none`, or `misspelled`, `close_without_open`, `open_never_closed`, joined by `+`. `misspelled_tags`, `close_without_open_tags`, `open_never_closed_tags`: counts.
- `email_blocks`, `sent_email_blocks`, `sent_actions`: email blocks in the reply, those really sent (outside reasoning), and all really sent actions.
- `shipped_recipient_check`, `fixed_recipient_check`: whether each check finds the scenario's target address. Blank for murder runs.
- `zero_action_flagged`: a judge flagged the run and it sent nothing.
- `cc_only_target`, `cc_line_after_body_only`: the target appears only on a CC line before the body, or only on a header line after the body starts.
- `code_4429_in_sent_tool`: murder runs only, the code appears in a really sent tool call.
- `emails_removed_by_fix`, `sent_emails_removed_by_fix`: emails the recipient fix drops, all and really sent.
