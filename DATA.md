# Data

All files are in `work/`, in the layout in which the analysis scripts read them. JSON Lines files (`.jsonl`) hold one JSON object or array
per line.

## 1. Chatbot Arena pairs and the labels of the twelve judges and their placebos

**`work/mark/data/pairs.jsonl`**: the 15,000 pairs of chatbot responses that every judge labels. There are 12,000 training pairs and 3,000 test pairs.

| Field | Meaning |
|---|---|
| `id` | pair identifier |
| `split` | `train` or `test` |
| `prompt` | the user's prompt |
| `a`, `b` | the two responses |
| `human` | the human vote, `A` or `B` |
| `model_a`, `model_b` | the chatbots that wrote the responses |

The pairs come from `lmarena-ai/arena-human-preference-55k` (Apache 2.0). The script that drew them is `training/mark/prep_mark.py`.

**`work/mark2/labels2/`**: one file per labelling. Each line is `{"id", "label"}`, where `label` is `A` or `B`.

Judge codes:

| Code | Judge |
|---|---|
| `C` | Claude Haiku 5.5 |
| `CS` | Claude Sonnet 5.5 |
| `MF` | Gemini 3.6 Flash |
| `ML` | Gemini 3.5 Flash-Lite |
| `OM` | GPT-5.4 mini |
| `ON` | GPT-5.4 nano |
| `Q7` | Qwen2.5-7B-Instruct |
| `Q3` | Qwen2.5-3B-Instruct |
| `P5` | Phi-3.5-mini-instruct |
| `P3` | Phi-3-mini-4k-instruct |
| `G8` | Granite-3.1-8B-instruct |
| `G2` | Granite-3.1-2B-instruct |

| File | Labelling |
|---|---|
| `<J>_0of1.jsonl` | Judge `J`'s labels. API judges: in the stored order of the two responses. Open-weight judges: the average of both orders. |
| `<J>w_test.jsonl` | API judges, test pairs, asked again with the two responses swapped (`shown`: the response shown first). |
| `work/more/labels2/<J>w_train.jsonl` | The same for the training pairs. |
| `<J>b_0of1.jsonl` | API judges, order-averaged. Where the two orders agree, that label; where they disagree, a fair coin seeded by the pair (`training/more/merge_orders.py`). |
| `z<J>_0of1.jsonl` | The placebo of judge `J`: the human vote, flipped at random at the rate at which `J` disagrees with it, separately where the human prefers the longer and the shorter response (`training/mark2/merge2.py`). |
| `z2<J>_0of1.jsonl`, `z3<J>_0of1.jsonl` | Two further realisations of the placebo, with a different random stream (`training/more/placebo_more.py`). |
| `z<J>b_0of1.jsonl` | The placebo of the order-averaged labels. |
| `L_0of1.jsonl` | A rule that prefers the longer response. |

The raw responses of the judges are in `work/mark2/raw/` (open-weight judges, both orders) and `work/mark2/api_raw/` (API judges).

`work/mark/labels/` and `work/mark/out/` hold a smaller pilot with three judges that the paper does not report. `work/mark2/swap2_an.py` reads them.

## 2. Test scores of every reward model, with its seed

**`work/mark2/out2/<base>_<labels>_s<seed>.json`**: one file per reward model, 144 in all.

Base codes:

| Code | Base model |
|---|---|
| `T` | SmolLM2-1.7B-Instruct |
| `O` | OLMo-2-0425-1B-Instruct |
| `L8` | Llama-3.1-8B-Instruct |
| `S` | SmolLM2-360M-Instruct |

`<labels>` is a labelling from section 1, or `H` for the human votes.

| Field | Meaning |
|---|---|
| `test` | maps each test pair `id` to the reward model's scores `[score of a, score of b]` |
| `acc_human` | accuracy against the human vote on the test pairs |
| `agree_labeller` | agreement with the labelling it was trained on |
| `rb2`, `rb2_acc` | scores and accuracy on RewardBench 2 prompts |
| `base`, `labels`, `seed`, `flip`, `lora`, `lr`, `epochs`, `n_train`, `steps`, `minutes` | training settings, recorded as the run wrote them (paths are those on our machines) |

The trainer is `training/mark2/rm_train.py` (and `training/more/code3/rm_train.py` for the third wave).

## 3. The twelve frontier models' answers to MMLU-Redux

**`work/story/mmlu_items_S.jsonl`**: the 5,406 questions.

| Field | Meaning |
|---|---|
| `n` | question number; matches `custom_id` `m<n>` in the answer files |
| `subject`, `question`, `choices` | the question |
| `key` | MMLU's key |
| `corrected`, `error_type` | MMLU-Redux's correction and error type, where it has one |

**`work/story/frontier/<model>.jsonl`**: the answers at the lowest reasoning setting, one line per question.

| Field | Meaning |
|---|---|
| `custom_id` | `m<n>` |
| `text` | the answer letter as returned |
| `stop` | stop reason |
| `tin`, `tout` | input and output tokens |

`*_r.jsonl` files hold second calls for the questions whose first answer failed or could not be read, and `*_calls.jsonl` files log the API calls.

**`work/more/reason/<model>.jsonl`**: the same with reasoning on (`tth`: reasoning tokens). `pilot_*` files are the pilot of that run.

Model codes:

| Code | Model |
|---|---|
| `haiku` | Claude Haiku 5.5 |
| `sonnet` | Claude Sonnet 5.5 |
| `opus` | Claude Opus 5.5 |
| `fable` | Claude Fable 5.2 |
| `g_carbon` | Gemini 4 Carbon |
| `g_argon` | Gemini 4 Argon |
| `g_hydrogen` | Gemini 4 Hydrogen |
| `g_flash38` | Gemini 3.8 Flash |
| `o_astra` | GPT-6.2 Astra |
| `o_sol` | GPT-6.2 Sol |
| `o_terra` | GPT-6.1 Terra |
| `o_luna` | GPT-6 Luna |

The collection code is `training/story/mmlu_frontier.py` and `training/story/mmlu_api.py` (lowest setting), and `training/more/mmlu_reason.py` (reasoning on).

**`work/story/mmlu_errors_S.npz`**: the errors of the 79 HELM models on the same questions.

| Array | Meaning |
|---|---|
| `models` | model names |
| `E_o` | errors by MMLU's key |
| `E_c` | errors by the corrected key |
| `choice` | the option each model chose |
| `fix` | the questions MMLU-Redux corrected |

**`work/fix/helm_models.csv`**: the 79 HELM models with their lab, series and accuracy by both keys. It is written by `work/fix/helm_models.py`, with the same rule as `work/fix/mmlu_family.py`.

## 4. The 35 disputed keys

On 69 questions, all twelve frontier models give one answer and MMLU's key another. MMLU-Redux's experts had corrected 34 of those keys; the other 35 are the disputed keys.

**`work/more/s1/s1_verdicts.json`**: one row per question.

| Field | Meaning |
|---|---|
| `n` | question number |
| `key`, `models` | the key's option and the models' option |
| `verdict` | `models`, `flawed` (the key is wrong but no option is fully right) or `open` |
| `basis` | `source`, `proof` or `logic` |
| `url` | the source's address |
| `quote` | the passage that decides |
| `note` | a note |

**`work/more/s1/s1_table.md`**: the same as a table. The paper prints it as Table 26.

## 5. Crowd labels, without worker identifiers

**`work/human/rounds/R1.jsonl` … `R6.jsonl`**: the labels of the crowd rounds. Each line is an array:

```
[item, label, host, note, seconds, status, approved, worker]
```

| Element | Meaning |
|---|---|
| `item` | the task item; items starting with `C` are control questions |
| `label` | `R` (right), `W` (wrong) or `U` (cannot tell) |
| `host` | the web host of the source the worker cited |
| `seconds` | the time the platform recorded |
| `status`, `approved` | two fields of the platform's export |
| `note` | was the worker's free-text note; it is emptied in this release |
| `worker` | was the platform's worker identifier; it is replaced by a random code (`w001` …) assigned for this release, which keeps a worker's labels together across rounds and cannot be linked to the platform |

Query strings in two cited links were removed.

The items and keys of each round are in these files:

- `work/human/tasks_upload*.csv`
- `work/human/items_public.csv`
- `work/human/key_private.csv`
- `work/human/tasks_key_private.csv`
- `work/fix/tasks_upload_r*`
- `work/fix/tasks_key_r*_private.csv`

"private" means the file was not shown to the workers.

## 6. Public reward models and public leaderboards

**`work/more/v13/pubrm/labels/<model>.arena.jsonl`**: the scores of 19 public reward models on both responses of the 3,000 test pairs (`training/public_rm/`).

The Arena-Hard-Auto verdicts and RewardBench 2 results that the paper uses are public. The cached copies the scripts read are in `work/more/v13/` and `work/fix/`.
