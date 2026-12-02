#!/bin/bash
# (2026-11-23) The swap experiment from stored model outputs to the paper's text: fetch finished models (when signed in),
# analyse, test the kinship correction, write the section, its appendix and the figure.
cd /root/explore/mark
if [ "${1:-}" = "sync" ]; then unset CLOUDSDK_AUTH_ACCESS_TOKEN; gcloud storage rsync -r gs://<bucket>/icml_a3/mark/out /root/explore/mark/out 2>&1 | tail -1; fi
echo "models: $(ls out | wc -l)"
python3 -I swap_an2.py > swap_an2.log 2>&1 && python3 -I kin_correct.py > kin_correct.log 2>&1 && python3 -I swap_tex2.py | head -1 && python3 -I swap_fig2.py | tail -1
grep -E "reward models:|own - other  |own - matched placebo  |every reference|rule: own  " swap_an2.log | cut -c1-260; grep -E "MAE|judge " kin_correct.log | cut -c1-200
