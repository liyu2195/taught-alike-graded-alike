# Taught Alike, Graded Alike

Code and data for the paper

> **Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes**
> Liang Yue and Eric A. Vance, University of Colorado Boulder, 2026.

Paper: https://arxiv.org/abs/2612.02380 · Repository: https://github.com/liyu2195/taught-alike-graded-alike

When strong models agree, their shared errors and their rankings are read as facts about the models. The paper shows that they are
made by three parties: the answer keys that grade the models, the teachers whose labels the models learn from, and the graders that
rank them. It does so with an audit of MMLU's answer key against twelve frontier models, published sources and a blind crowd check;
with 144 reward models whose teacher we assign (twelve LLM judges, placebos with each judge's accuracy and taste for length, and
human votes); and with the rankings that thirteen graders give those reward models. This repository holds everything needed to check
those results: the labels, the reward models' test scores, the models' answers, the crowd's labels, and the scripts that compute every
number, table and figure of the paper from them.

## What is here

| Folder or file | Content |
|---|---|
| `paper/` | LaTeX source of the paper (`main.tex`; `main.bbl` is included) |
| `work/` | Every script behind the paper's numbers, tables and figures, with the files they read and the outputs they wrote, in the project's own layout |
| `training/` | The code that collected the labels (API and open-weight judges), built the placebos, collected the frontier models' MMLU answers, trained the reward models and scored the public reward models, as it ran |
| `DATA.md` | The released data: where each item is and what its fields mean |
| `INDEX.md` | Which script writes each macro file, table and figure of the paper, which files it reads, and what each analysis script computes |
| `RERUN.md` | What we reran from a fresh copy of this repository, and what came out |
| `check_paper.py` | Regenerates the paper's numbers, tables and figures from `work/` and compares them with `paper/` |

## Checking the paper

```
pip install -r requirements.txt
python3 check_paper.py --figures
```

`check_paper.py` works on a temporary copy of the repository. It runs the scripts that write the paper's macro files (`paper/nums*.tex`),
its number tables and its figures, in the order they were written, and compares the results with the paper. Its last lines read:

```
macros the paper uses: 623; regenerated with the same value: 623
tables written by scripts: 30; with the same numbers: 30
figures: 6; pixel-identical: 6
RESULT: OK
```

Four tables had a label reworded by hand after the script wrote them; the check compares their numbers. Figures are compared pixel by
pixel; other versions of matplotlib or its fonts can change pixels without changing the data.

To build the paper: `cd paper && pdflatex main && pdflatex main` (`main.bbl` is included; with BibTeX: `pdflatex main && bibtex main && pdflatex main && pdflatex main`).

## Rerunning an analysis

Each script runs from its own folder:

```
cd work/more/an && python3 -I w3_an.py          # writes w3_an.json
```

The scripts find the top folder of the repository by the file `.repo_root`, so the repository can live anywhere. The usage line at the
top of each script says what it reads and writes, and `INDEX.md` lists them all. `RERUN.md` records which scripts we reran from a fresh
copy and whether they wrote the same files again.

The labelling and training code in `training/` is the code as it ran on our machines and through the model APIs. It needs API keys,
GPUs and the base models, and it is there to document how the released labels and scores were made, not to be rerun as is.

## Data

`DATA.md` describes every file. In short:

- **Labels of the twelve judges and their placebos** on 15,000 Chatbot Arena pairs: `work/mark2/labels2/`, `work/more/labels2/`; the pairs, with the human vote: `work/mark/data/pairs.jsonl`
- **Test scores of every reward model, with its seed and settings**: `work/mark2/out2/` (144 reward models)
- **The twelve frontier models' answers to MMLU-Redux**, at the lowest reasoning setting and with reasoning on: `work/story/frontier/`, `work/more/reason/`
- **The 35 disputed keys**, with the deciding source, its address and the quoted passage: `work/more/s1/s1_verdicts.json`, `work/more/s1/s1_table.md`
- **The crowd's labels**, without worker identifiers: `work/human/rounds/`, with the task files in `work/human/` and `work/fix/`
- **The 79 HELM models with lab and series**: `work/fix/helm_models.csv`

## Licence

Code: MIT (`LICENSE`). Data that we produced: CC BY 4.0. Third-party data keep their own licences (`LICENSE-DATA.md`).

## Citation

```
@article{yue2026taught,
  title   = {Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes},
  author  = {Yue, Liang and Vance, Eric A.},
  journal = {arXiv preprint arXiv:2612.02380},
  year    = {2026}
}
```
