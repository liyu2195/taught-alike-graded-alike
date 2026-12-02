# Labelling, collection and training code

This is the code that made the released labels, answers and scores, as it ran. It needs API keys, GPUs and the base models. It is here
to document how the data in `work/` was made. It is not meant to be rerun as is. Names of our cloud storage and projects are replaced by
placeholders such as `<bucket>`.

## Swap experiment: pairs, judges and placebos

| Script | What it did |
|---|---|
| `mark/prep_mark.py` | Drew the 15,000 Chatbot Arena pairs (`work/mark/data/pairs.jsonl`) |
| `mark2/judge_label.py`, `more/code3/judge_label.py` | Labels of the open-weight judges, in both presentation orders (transformers, on GPUs) |
| `mark2/mark_claude2.py` | Labels of the Claude judges in the stored order (Message Batches API) |
| `mark2/mark_api2.py` | Labels of the Gemini and GPT judges in the stored order |
| `mark2/mark_gem_batch.py` | The rest of the Gemini 3.5 Flash labels, through the Batch API |
| `more/mark_claude3.py`, `more/mark_api3.py`, `more/mark_gem_batch3.py` | The same judges in the swapped order |
| `more/merge_orders.py` | The order-averaged labels (`<J>b`) |
| `mark2/merge2.py` | Merging and the placebos (`z<J>`) |
| `more/placebo_more.py` | Further placebo realisations (`z2<J>`, `z3<J>`) |
| `mark2/rm_train.py`, `more/code3/rm_train.py` | Training and scoring of the reward models: LoRA, two epochs over the training pairs, everything but the labels identical across students; scores the 3,000 test pairs and RewardBench 2 (`work/mark2/out2/`) |
| `more/lanes_wave3.sh`, `mark/swap_all.sh` | The job scripts that ran them |
| `mark/` | The pilot with three judges |

## MMLU

| Script | What it did |
|---|---|
| `story/mmlu_frontier.py`, `story/mmlu_api.py` | The twelve frontier models' answers at the lowest reasoning setting (`work/story/frontier/`) |
| `more/mmlu_reason.py` | The same with reasoning on (`work/more/reason/`) |

## Public reward models

| Script | What it did |
|---|---|
| `public_rm/rm_score.py` | Scored both responses of the 3,000 test pairs with 19 public reward models, at the revisions in `models.json` (`work/more/v13/pubrm/labels/`) |
| `public_rm/icml_a3_rm.sh` | The job script that ran it |
