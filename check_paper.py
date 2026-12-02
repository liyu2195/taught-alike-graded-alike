"""Regenerate the paper's numbers, tables and figures from the files in work/ and compare them with the paper in paper/.

Works on a temporary copy of the repository, so nothing here is changed. Steps:
  1. run the scripts that write the macro files (paper/nums*.tex), the number tables and the figures, in the order they were written;
  2. compare every macro that the paper's text and tables use with its regenerated value;
  3. compare the number tables (LaTeX comments ignored) and, with --figures, the figures pixel by pixel.
usage: python3 check_paper.py [--figures] [--keep]"""
import filecmp, glob, os, re, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.abspath(__file__))
GENERATORS = [  # (script in work/, needs the paper folder as argument)
    ("reframe/gen_reframe.py", False), ("fix/gen_mmlu_more.py", False), ("mark2/swap2_tex.py", False),
    ("more/an/gen_v7.py", False), ("more/an/gen_v8.py", False), ("more/an/gen_v9.py", False), ("more/an/gen_v10.py", False),
    ("more/an/gen_v10_app.py", False), ("more/an/gen_v11.py", False), ("more/an/gen_v11b.py", False), ("more/v12/gen_v12.py", False),
    ("more/v13/gen_v13.py", True), ("more/v13/gen_v13b.py", True), ("more/v13/gen_v13b_tabs.py", True), ("more/v13/gen_v132.py", False),
    ("more/v13/gen_v133.py", False), ("fix/gen_mmlu3.py", False), ("fix/gen_r5.py", False)]
FIGURES = [("more/v13/make_figs13.py", False), ("more/an/make_figs11.py", False), ("more/an/make_figs7.py", False),
           ("more/an/make_figs11_root.py", False), ("more/v14/make_fig_law.py", True)]
# Tables whose wording or layout was edited by hand after the script wrote them; their numbers are compared, not their text.
HAND_EDITED = {"tab_readings.tex": "one row label reworded", "tab_sw2classes.tex": "'kind' renamed 'group'",
               "tab_sw2judges.tex": "'kind' renamed 'group'", "tab_sw2students.tex": "'kind' renamed 'group'"}
def macros(folder):
    m = {}
    for f in sorted(glob.glob(f"{folder}/nums*.tex")):
        for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", open(f).read(), re.M): m[k] = v
    return m
def strip(t): return [l.strip() for l in re.sub(r"(?<!\\)%.*", "", t).splitlines() if l.strip()]
def numbers(t): return re.findall(r"-?\d+(?:\.\d+)?", "\n".join(strip(t)))
def run(cmd, cwd):
    r = subprocess.run([sys.executable, "-I", *cmd], cwd=cwd, capture_output=True, text=True)
    if r.returncode: sys.exit(f"FAILED: {' '.join(cmd)} in {cwd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
def main():
    tmp = tempfile.mkdtemp(prefix="taught_alike_check_"); copy = f"{tmp}/repo"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    shipped = f"{tmp}/paper_shipped"; shutil.copytree(f"{ROOT}/paper", shipped)
    steps = GENERATORS + (FIGURES if "--figures" in sys.argv else [])
    for script, needs_arg in steps:
        d = os.path.dirname(f"{copy}/work/{script}"); print("running", script, flush=True)
        run([os.path.basename(script)] + ([f"{copy}/paper"] if needs_arg else []), d)
    S, R = macros(shipped), macros(f"{copy}/paper")
    used = set()
    for f in glob.glob(f"{shipped}/*.tex"):
        if not os.path.basename(f).startswith("nums"): used |= set(re.findall(r"\\([A-Za-z]+)", open(f).read()))
    U = sorted(k for k in S if k in used); bad = [k for k in U if R.get(k) != S[k]]
    print(f"\nmacros the paper uses: {len(U)}; regenerated with the same value: {len(U) - len(bad)}")
    for k in bad: print(f"   DIFFERS \\{k}: paper {S[k]!r}, regenerated {R.get(k)!r}")
    tabs = sorted(os.path.basename(f) for f in glob.glob(f"{shipped}/tab_*.tex") if os.path.exists(f"{copy}/paper/{os.path.basename(f)}"))
    tab_bad = []
    for t in tabs:
        a, b = open(f"{shipped}/{t}").read(), open(f"{copy}/paper/{t}").read()
        if strip(a) == strip(b): continue
        if t in HAND_EDITED and numbers(a) == numbers(b): print(f"   {t}: same numbers; {HAND_EDITED[t]} by hand"); continue
        tab_bad.append(t)
    print(f"tables written by scripts: {len(tabs)}; with the same numbers: {len(tabs) - len(tab_bad)}" + (f"; DIFFER: {tab_bad}" if tab_bad else ""))
    fig_bad = []
    if "--figures" in sys.argv:
        import numpy as np
        from PIL import Image
        for f in sorted(glob.glob(f"{shipped}/figs/*.pdf")):
            imgs = []
            for p in (f, f"{copy}/paper/figs/{os.path.basename(f)}"):
                o = f"{tmp}/{len(imgs)}_{os.path.basename(f)}"; subprocess.run(["pdftoppm", "-r", "100", "-png", "-singlefile", p, o], check=True)
                imgs.append(np.asarray(Image.open(o + ".png").convert("L"), dtype=float))
            same = imgs[0].shape == imgs[1].shape and np.abs(imgs[0] - imgs[1]).max() == 0
            if not same: fig_bad.append(os.path.basename(f))
        print(f"figures: {len(glob.glob(f'{shipped}/figs/*.pdf'))}; pixel-identical: {len(glob.glob(f'{shipped}/figs/*.pdf')) - len(fig_bad)}" + (f"; differ: {fig_bad} (fonts or library versions can change pixels)" if fig_bad else ""))
    if "--keep" in sys.argv: print("regenerated copy kept in", copy)
    else: shutil.rmtree(tmp)
    print("RESULT:", "OK" if not bad and not tab_bad else "DIFFERENCES FOUND")
    sys.exit(1 if bad or tab_bad else 0)
if __name__ == "__main__": main()
