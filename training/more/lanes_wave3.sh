# (2026-11-24) The control lines of the wave-3 lanes that are still waiting for a machine (sourced by the round script).
BASES='P_BASES="T=HuggingFaceTB/SmolLM2-1.7B-Instruct,S=HuggingFaceTB/SmolLM2-360M-Instruct,O=allenai/OLMo-2-0425-1B-Instruct,L8=gs://<bucket>/acl_st/models/meta-llama/Llama-3.1-8B-Instruct" P_TRAIN="T=--lora 16 --lr 1e-4 --epochs 2;S=--epochs 2;O=--lora 16 --lr 1e-4 --epochs 2;L8=--lora 16 --lr 1e-4 --epochs 2 --mb 8 --gc"'
PRE8='P_PRE="gs://<bucket>/acl_st/models/meta-llama/Llama-3.1-8B-Instruct" P_HOURS=3.0'
PRE='P_PRE="HuggingFaceTB/SmolLM2-1.7B-Instruct,allenai/OLMo-2-0425-1B-Instruct" P_HOURS=3.0'
declare -A LANE
LANE[st-c2]="P_STEPS=\"train|L8|zMF|1\" $BASES $PRE8"
LANE[st-c4]="P_STEPS=\"train|L8|zOM|1\" $BASES $PRE8"
LANE[st-c5]="P_STEPS=\"train|L8|Q7|1\" $BASES $PRE8"
LANE[st-d1]="P_STEPS=\"train|O|zP5|1;train|T|z2P5|2;train|T|z3P5|3\" $BASES $PRE"     # st-rl16 lane 1
LANE[st-d2]="P_STEPS=\"train|O|P3|1;train|T|P3|3;train|T|z2P3|2\" $BASES $PRE"        # st-rl16 lane 2
LANE[st-d3]="P_STEPS=\"train|O|zML|1;train|T|OM|3;train|T|z3ML|3\" $BASES $PRE"       # st-rl4 lane 1
LANE[st-d4]="P_STEPS=\"train|O|OM|1;train|O|zOM|1;train|T|z2OM|2\" $BASES $PRE"       # st-rl4 lane 2
LANE[st-d5]="P_STEPS=\"train|O|ON|1;train|T|ON|3;train|T|z3OM|3\" $BASES $PRE"        # st-rl5 lane 1
LANE[st-d6]="P_STEPS=\"train|O|zON|1;train|T|z2ON|2;train|T|z3ON|3\" $BASES $PRE"     # st-rl5 lane 2
LANE[st-d7]="P_STEPS=\"train|O|zP3|1;train|T|G8|3;train|T|z3P3|3\" $BASES $PRE"       # st-rl10 lane 1
LANE[st-d8]="P_STEPS=\"train|O|G8|1;train|O|zG8|1;train|T|z2G8|2\" $BASES $PRE"       # st-rl10 lane 2
declare -A OLD; OLD[st-d1]=st-rl16; OLD[st-d2]=st-rl16; OLD[st-d3]=st-rl4; OLD[st-d4]=st-rl4; OLD[st-d5]=st-rl5; OLD[st-d6]=st-rl5; OLD[st-d7]=st-rl10; OLD[st-d8]=st-rl10
LANE[st-d9]="P_STEPS=\"train|O|CS|1;train|O|zCS|1;train|T|z2CS|2\" $BASES $PRE"       # st-rl2 lane 1
LANE[st-d10]="P_STEPS=\"train|O|MF|1;train|T|MF|3;train|T|z3CS|3\" $BASES $PRE"       # st-rl2 lane 2
LANE[st-d11]="P_STEPS=\"train|O|zMF|1;train|T|z2MF|2;train|T|z3MF|3\" $BASES $PRE"    # st-rl3 lane 1
LANE[st-d12]="P_STEPS=\"train|O|ML|1;train|T|ML|3;train|T|z2ML|2\" $BASES $PRE"       # st-rl3 lane 2
PRET='P_PRE="HuggingFaceTB/SmolLM2-1.7B-Instruct" P_HOURS=3.0'
LANE[st-d13]="P_STEPS=\"train|T|ONb|1;train|T|zONb|1;train|T|ONb|2\" $BASES $PRET"    # st-pa (one lane)
OLD[st-d9]=st-rl2; OLD[st-d10]=st-rl2; OLD[st-d11]=st-rl3; OLD[st-d12]=st-rl3; OLD[st-d13]=st-pa
LANE[st-c7]="P_STEPS=\"train|L8|CS|1\" $BASES $PRE8"        # from st-rl8 (its disk had too little room for the 8B base)
LANE[st-c8]="P_STEPS=\"train|L8|zCS|1\" $BASES $PRE8"       # from st-rl8
