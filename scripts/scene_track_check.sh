#!/usr/bin/env bash
set -euo pipefail

# ── scene_track_check.sh — does a track model still see the points in a new scene? ──
#
# The TRACKER route of the scene check: RoboTracker labels a few episodes
# recorded in the new scene, and the model's predicted points are compared
# with those labels. No clicking: the starting points are carried over from a
# reference dataset you already clicked (prefill_track_points.py).
#
#   1. prefill_track_points.py   suggestions (starting points) for every episode,
#                                from the reference dataset's clicks
#   2. track_points.py           RoboTracker tracks + preview sheets
#   3. build_track_dataset.py    a track copy of the scene dataset
#   4. check_policy_openloop.py  the model on the copy: tracker comparison,
#                                --track-score, sheets (and --occlusion if asked)
#
# Each step is skipped when its output exists, so a rerun continues where it
# stopped. Runs from a crisp_gym clone (it finds the tools next to itself), on
# a machine with a GPU (RoboTracker and the model both need one).
#
# REQUIRED
#   DATASET=/workspace/datasets/new_scene/lerobot        a few episodes in the new scene
#                                                        (teleop or a rollout); ALL are tracked
#   CKPT=.../checkpoints/last/pretrained_model           the track-trained model
#   REF_DATASET=/workspace/datasets/franka_electricbox/lerobot     clicked reference
#   REF_QUERIES=/workspace/datasets/franka_electricbox/track_queries.json
#
# OPTIONAL
#   ROBOTRACK=/workspace/team/anglica/robotrack   robotrack clone (else installed robotrack)
#   OUT=<scene>_scene_check     work folder; default beside the dataset folder,
#                               never inside it (it may be a git/DVC repository)
#   REF_EPISODE=                reference episode (default: its first clicked one)
#   FRAME=0                     frame of each episode the starting points go on
#   STRIDE=5  MAX_FRAMES=2000   frames evaluated by the check
#   SEEDS=3   SCORE_FRAMES=16   --track-score seed spread
#   OCCLUSION=0                 1 = also write occlusion maps ($OUT/occlusion)
#   DRY_RUN=0                   1 = print the commands, run nothing
#
# Command-line arguments are appended to the check_policy_openloop.py command.
#
#   DATASET=/workspace/datasets/scene_b/lerobot \
#   CKPT=/workspace/team/anglica/outputs/train/groot_franka_electricbox_tracks_20261127_021344/checkpoints/last/pretrained_model \
#   REF_DATASET=/workspace/datasets/franka_electricbox/lerobot \
#   REF_QUERIES=/workspace/datasets/franka_electricbox/track_queries.json \
#   ROBOTRACK=/workspace/team/anglica/robotrack \
#       bash scripts/scene_track_check.sh
#
# OUTPUT ($OUT): suggestions.json, tracks/ (RoboTracker, with previews),
# track_copy/ (the dataset with tracks), sheets/ (model vs tracker),
# score.json (the score and the tracker comparison per point), check.log.
# Look at tracks/preview_*.png first: the comparison is only as good as the
# carried-over starting points.

fail() { echo "$*" >&2; exit 2; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$REPO/crisp_gym/scripts"
for t in prefill_track_points.py track_points.py build_track_dataset.py check_policy_openloop.py; do
    [ -f "$TOOLS/$t" ] || fail "Missing $TOOLS/$t: run this script from a crisp_gym clone."
done

DATASET="${DATASET:-}"
CKPT="${CKPT:-}"
REF_DATASET="${REF_DATASET:-}"
REF_QUERIES="${REF_QUERIES:-}"
[ -n "$DATASET" ] || fail "Set DATASET=/path/to/the/new/scene/dataset"
[ -n "$CKPT" ] || fail "Set CKPT=/path/to/checkpoints/last/pretrained_model (the track-trained model)"
[ -n "$REF_DATASET" ] || fail "Set REF_DATASET=/path/to/the/clicked/reference/dataset"
[ -n "$REF_QUERIES" ] || fail "Set REF_QUERIES=/path/to/its/track_queries.json"
if [ ! -d "$DATASET/meta" ] && [ -d "$DATASET/lerobot/meta" ]; then
    DATASET="$DATASET/lerobot"
fi
[ -f "$DATASET/meta/info.json" ] || fail "No meta/info.json under $DATASET"
[ -d "$CKPT" ] || fail "No checkpoint folder at $CKPT"
[ -f "$REF_QUERIES" ] || fail "No reference clicks at $REF_QUERIES"
DATASET="$(cd "$DATASET" && pwd)"

if [ "$(basename "$DATASET")" = "lerobot" ]; then
    SCENE="$(dirname "$DATASET")"
else
    SCENE="$DATASET"
fi
OUT="${OUT:-${SCENE}_scene_check}"
ROBOTRACK="${ROBOTRACK:-}"
REF_EPISODE="${REF_EPISODE:-}"
FRAME="${FRAME:-0}"
STRIDE="${STRIDE:-5}"
MAX_FRAMES="${MAX_FRAMES:-2000}"
SEEDS="${SEEDS:-3}"
SCORE_FRAMES="${SCORE_FRAMES:-16}"
OCCLUSION="${OCCLUSION:-0}"
DRY_RUN="${DRY_RUN:-0}"
for v in FRAME STRIDE MAX_FRAMES SEEDS SCORE_FRAMES; do
    [[ "${!v}" =~ ^[0-9]+$ ]] || fail "$v must be a whole number, got: ${!v}"
done
[ "$OCCLUSION" = "0" ] || [ "$OCCLUSION" = "1" ] || fail "OCCLUSION must be 0 or 1"
[ "$DRY_RUN" = "0" ] || [ "$DRY_RUN" = "1" ] || fail "DRY_RUN must be 0 or 1"
case "$OUT/" in "$DATASET"/*) fail "OUT=$OUT is inside the dataset folder; put it beside it." ;; esac

N_EP="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["total_episodes"]))' "$DATASET/meta/info.json")"
[ "$N_EP" -gt 0 ] || fail "$DATASET has no episodes"
EPISODES=($(seq 0 $((N_EP - 1))))
PREVIEW=("${EPISODES[@]:0:5}")

run() {
    printf '==> '; printf '%q ' "$@"; printf '\n'
    if [ "$DRY_RUN" = "1" ]; then
        return 0
    fi
    "$@"
}

echo "==> scene $DATASET ($N_EP episodes) -> $OUT"
[ "$DRY_RUN" = "1" ] || mkdir -p "$OUT"

# 1. starting points carried over from the reference clicks
if [ -f "$OUT/suggestions.json" ]; then
    echo "==> $OUT/suggestions.json exists: not redone."
else
    CMD=(python "$TOOLS/prefill_track_points.py" --root "$DATASET"
         --reference-root "$REF_DATASET" --reference-queries "$REF_QUERIES"
         --frame "$FRAME" --out "$OUT/suggestions.json")
    [ -n "$REF_EPISODE" ] && CMD+=(--reference-episode "$REF_EPISODE")
    [ -n "$ROBOTRACK" ] && CMD+=(--robotrack-repo "$ROBOTRACK")
    run "${CMD[@]}"
fi

# 2. RoboTracker on every episode (skipped when every episode has its tracks)
have=0
for e in "${EPISODES[@]}"; do
    [ -f "$(printf '%s/tracks/episode_%06d.npz' "$OUT" "$e")" ] && have=$((have + 1))
done
if [ "$have" -eq "$N_EP" ]; then
    echo "==> all $N_EP episodes have tracks in $OUT/tracks: not redone."
else
    CMD=(python "$TOOLS/track_points.py" --root "$DATASET" --queries "$OUT/suggestions.json"
         --out "$OUT/tracks" --preview "${PREVIEW[@]}")
    [ -n "$ROBOTRACK" ] && CMD+=(--robotrack-repo "$ROBOTRACK")
    run "${CMD[@]}"
fi

# 3. the track copy (its stamp is written last: a folder without it is an interrupted build)
if [ -f "$OUT/track_copy/meta/track_targets.json" ]; then
    echo "==> $OUT/track_copy exists: not rebuilt."
elif [ -e "$OUT/track_copy" ]; then
    fail "$OUT/track_copy exists without meta/track_targets.json (an interrupted build?). Remove it and rerun."
else
    run python "$TOOLS/build_track_dataset.py" --root "$DATASET" --tracks "$OUT/tracks" \
        --queries "$OUT/suggestions.json" --out "$OUT/track_copy"
fi

# 4. the model on the copy
CHECK=(python "$TOOLS/check_policy_openloop.py" --path "$CKPT" --repo-id "$OUT/track_copy"
       --episodes "${EPISODES[@]}" --stride "$STRIDE" --max-frames "$MAX_FRAMES"
       --track-sheets "$OUT/sheets" --track-score --track-score-seeds "$SEEDS"
       --track-score-frames "$SCORE_FRAMES" --track-score-json "$OUT/score.json")
[ "$OCCLUSION" = "1" ] && CHECK+=(--occlusion "$OUT/occlusion")
CHECK+=("$@")
if [ "$DRY_RUN" = "1" ]; then
    run "${CHECK[@]}"
    echo "(dry run: nothing was run)"
    exit 0
fi
set +e
run "${CHECK[@]}" 2>&1 | tee "$OUT/check.log"
status=${PIPESTATUS[0]}
set -e
[ "$status" -eq 0 ] || { echo "==> check FAILED (exit $status); log: $OUT/check.log" >&2; exit "$status"; }
echo
echo "==> Done. In $OUT:"
echo "    tracks/preview_*.png   RoboTracker's tracks: check the starting points first"
echo "    sheets/                the model's points (circles) vs RoboTracker's (solid)"
echo "    score.json             per point: the score and the comparison with RoboTracker"
echo "    check.log              the full report"
