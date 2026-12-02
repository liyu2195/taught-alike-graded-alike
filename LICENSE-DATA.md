# Licence of the data

Everything in this repository that is not code and that we produced ourselves is licensed under Creative Commons Attribution 4.0
International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/): the judges' labels and their placebos, the reward models' test
scores, the frontier models' answers, the source checks of the disputed keys, the crowd's labels, the analysis outputs, the tables and the
figures.

Third-party data keep their own licences:

- The Chatbot Arena pairs in `work/mark/data/pairs.jsonl` come from `lmarena-ai/arena-human-preference-55k` (Apache 2.0). Please also cite
  Chiang et al. (2024), "Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference".
- The MMLU questions (`work/story/mmlu_items_S.jsonl`) come from MMLU (Hendrycks et al., 2021) with the corrections of MMLU-Redux
  (Gema et al., 2025). The HELM error matrices (`work/story/mmlu_errors_S.npz`) are derived from HELM's public per-item results
  (Liang et al., 2023). The cleaned benchmarks are from Platinum Benchmarks (Vendrow et al., 2025), and the RewardBench 2 results and the
  Arena-Hard-Auto verdicts from their public releases. See the original releases for their terms.

The labels, answers and scores were generated with the models named in the paper; the terms of those models apply to the models, not to
this repository. The crowd's labels were collected on a crowdsourcing platform; the release holds no worker
identifiers and no free-text notes.
