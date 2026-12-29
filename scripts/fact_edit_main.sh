#!/usr/bin/env bash
#
# The main experiment of the stated/silent scheme: one writer, or all three in
# parallel, on all 120 detection premises (experiments/pilots/fact_edit_pilot.py
# --split main). Each writer writes its own bases and independent samples and
# edits its own bases; Sonnet 5.6 lists the facts, GPT-6-sol reads them,
# GLM-5.3-Flash paraphrases.
#
#   scripts/fact_edit_main.sh grok-4.7               # one writer
#   scripts/fact_edit_main.sh all                    # the three, in parallel
#   scripts/fact_edit_main.sh gpt-6-sol --workers 16 # extra args go to every stage
#
# Stages, in order: base facts label select edit control attack decode
# continuity report export. Every stage resumes, so rerunning the command
# retries what failed. Data: data/experiments/pilots/fact_edit[_<writer>]/main;
# the detection cells: data/experiments/pilots/fact_edit_main/phase1_texts.
# With all, each writer logs to $DATA_DIR/logs/fact_edit_main/<writer>.log.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

WRITERS=(gpt-6-sol deepseek-flash grok-4.7)
STAGES=(base facts label select edit control attack decode continuity report export)

run_writer() {
    local writer="$1"
    shift
    for stage in "${STAGES[@]}"; do
        run_py experiments.pilots.fact_edit_pilot "$stage" --split main --writer "$writer" "$@"
    done
}

if [ $# -lt 1 ]; then
    echo "usage: $0 <gpt-6-sol|deepseek-flash|grok-4.7|all> [args for every stage]" >&2
    exit 2
fi
target="$1"
shift

if [ "$target" = "all" ]; then
    logs="$DATA_DIR/logs/fact_edit_main"
    mkdir -p "$logs"
    pids=()
    for writer in "${WRITERS[@]}"; do
        log "$writer -> $logs/$writer.log"
        run_writer "$writer" "$@" >"$logs/$writer.log" 2>&1 &
        pids+=($!)
    done
    status=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            warn "${WRITERS[$i]} failed; see $logs/${WRITERS[$i]}.log and rerun it"
            status=1
        fi
    done
    exit "$status"
fi

run_writer "$target" "$@"
