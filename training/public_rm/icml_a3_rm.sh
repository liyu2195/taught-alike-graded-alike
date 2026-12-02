#!/bin/bash
# (2026-11-22) Reward-model arm: texts scored by open reward models through rm_score.py (in <bucket>/icml_a3/code/).
# One GPU. Nothing is tuned. Models run one after another; each model's download is deleted before the next.
# Control file keys:
#   P_NAME    output folder: <bucket>/icml_a3/passes/<P_NAME>/
#   P_MODELS  "label|hub name|revision;..."
#   P_ITEMS   a gs:// folder with the item files
#   P_RUNS    "run|items file|ids file or -;..."   (every run for every model)
#   P_HOURS   no new model is started after this many hours (default 2)      P_BS  batch size (default 32)
# Output: labels/<model label>.<run>.jsonl, synced to the bucket every 5 minutes. Always writes its .done marker and shuts the VM down.
set -u
D=$WORK/icml_a3; mkdir -p $D && cd $D
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=$D/hf PYTHONUNBUFFERED=1
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
P_NAME=""; P_MODELS=""; P_ITEMS=""; P_RUNS=""; P_HOURS=2; P_BS=32
eval "$(gcloud storage cat $BUCKET/acl_st/control/st_${HOST}_$JOB 2> /dev/null)"
SYNC_PID=""
finish() {
  [ -n "$SYNC_PID" ] && { pkill -P $SYNC_PID 2> /dev/null; kill $SYNC_PID 2> /dev/null; }
  gcloud storage cp $WORK/logs/$JOB.log $BUCKET/status/$HOST/$JOB.log > /dev/null 2>&1
  gcloud storage cp $WORK/logs/$JOB.log $BUCKET/status/$HOST/$JOB.done > /dev/null 2>&1
  log "shutting the VM down"; sleep 15; shutdown -h now; exit 0
}
[ -n "$P_NAME" ] && [ -n "$P_MODELS" ] && [ -n "$P_RUNS" ] && [ -n "$P_ITEMS" ] || { log "P_NAME, P_MODELS, P_ITEMS and P_RUNS are required"; finish; }
for i in $(seq 1 30); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done
need="import torch, transformers, numpy, accelerate, safetensors, huggingface_hub; v = tuple(int(''.join(c for c in x if c.isdigit()) or 0) for x in transformers.__version__.split('.')[:2]); assert v >= (4, 47), transformers.__version__; assert torch.cuda.is_available()"
PY=""
for cand in ${A3_PY:-} $WORK/acl_st/env/bin/python $D/env/bin/python; do
  [ -x $cand ] && $cand -c "$need" > /dev/null 2>&1 && { PY=$cand; break; }
done
if [ -z "$PY" ]; then
  log "building a python environment in $D/env"
  if ! python3 -c "import ensurepip" > /dev/null 2>&1; then { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.10-venv; } > /dev/null 2>&1; fi
  rm -rf $D/env; python3 -m venv $D/env && $D/env/bin/pip install -q torch "transformers>=4.47" accelerate numpy safetensors huggingface_hub 2>&1 | tail -2
  $D/env/bin/python -c "$need" && PY=$D/env/bin/python
fi
[ -n "$PY" ] || { log "no usable python environment"; finish; }
log "python $PY: $($PY -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0))' 2>&1 | tail -1)"
rm -rf $D/hf/hub $D/hf/xet 2> /dev/null; df -h $D | tail -1
X=$D/rm_code; rm -rf $X; mkdir -p $X/extra
gcloud storage cp -q $BUCKET/icml_a3/code/rm_score.py $X/rm_score.py > /dev/null 2>&1 && [ -s $X/rm_score.py ] || { log "rm_score.py missing"; finish; }
gcloud storage cp -q -r "$P_ITEMS/*" $X/extra/ > /dev/null 2>&1
log "rm_score.py sha256 $(sha256sum $X/rm_score.py | cut -c1-16); extra files: $(ls $X/extra | tr '\n' ' ')"
O=$D/passes/$P_NAME; mkdir -p $O/labels
( while sleep 300; do gcloud storage rsync -r $O $BUCKET/icml_a3/passes/$P_NAME > /dev/null 2>&1; gcloud storage cp $WORK/logs/$JOB.log $BUCKET/status/$HOST/$JOB.log > /dev/null 2>&1; done ) > /dev/null 2>&1 &
SYNC_PID=$!
T0=$(date +%s)
IFS=';' read -ra MODELS <<< "$P_MODELS"; IFS=';' read -ra RUNS <<< "$P_RUNS"
for M in "${MODELS[@]}"; do
  [ -z "${M// /}" ] && continue
  IFS='|' read -r ML HUB REV <<< "$M"
  if [ $(( $(date +%s) - T0 )) -gt $(awk "BEGIN{print int($P_HOURS * 3600)}") ]; then log "time limit of $P_HOURS h: model $ML not started"; continue; fi
  log "model $ML: $HUB @ $REV"
  IL=""; OL=""
  for R in "${RUNS[@]}"; do
    [ -z "${R// /}" ] && continue
    IFS='|' read -r RL ITF IDF <<< "$R"
    log "  run $ML.$RL: items $ITF ($(sha256sum $X/extra/$ITF | cut -c1-12), $(wc -l < $X/extra/$ITF) lines)"
    IL="$IL${IL:+,}$X/extra/$ITF"; OL="$OL${OL:+,}$O/labels/$ML.$RL.jsonl"
  done
  $PY $X/rm_score.py "$HUB" "$REV" "$IL" - "$OL" --bs $P_BS 2>&1 | grep --line-buffered -v "^Warning: You are sending\|Loading weights\|^Notes:\|UNEXPECTED\|^- "
  log "  model $ML: exit ${PIPESTATUS[0]}; lines: $(for f in ${OL//,/ }; do echo -n "$(basename $f .jsonl)=$(wc -l < $f 2> /dev/null) "; done)"
  gcloud storage rsync -r $O $BUCKET/icml_a3/passes/$P_NAME > /dev/null 2>&1
  rm -rf $D/hf/hub $D/hf/xet 2> /dev/null; log "model $ML finished; download removed; $(df -h $D | tail -1 | awk '{print $4}') free"
done
gcloud storage rsync -r $O $BUCKET/icml_a3/passes/$P_NAME > /dev/null 2>&1 && log "uploaded to icml_a3/passes/$P_NAME/"
finish
