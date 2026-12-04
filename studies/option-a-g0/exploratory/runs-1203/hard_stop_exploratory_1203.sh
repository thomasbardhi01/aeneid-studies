#!/bin/sh
# Spend guard for the exploratory run: stop this pod at the given UTC time whatever is running.
END=$(date -u -d "$1" +%s)
while [ $(date -u +%s) -lt $END ]; do sleep 30; done
echo "HARD_STOP $(date -u +%FT%TZ); stopping the pod"
runpodctl stop pod $RUNPOD_POD_ID
