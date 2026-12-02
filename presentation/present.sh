#!/usr/bin/env bash
# Present the talk. Run from anywhere:  presentation/present.sh   (or with scene names)
#
# QT_QPA_PLATFORMTHEME=generic stops Qt from loading its GNOME integration, which crashes on
# recent GNOME ("GLib-GIO-ERROR ... does not contain a key named 'antialiasing'").
set -euo pipefail
cd "$(dirname "$0")/.."
export QT_QPA_PLATFORMTHEME=generic
# Silence Qt Multimedia's per-clip decoder logs ("Input #0 ...", "No HW decoder found");
# they're informational, and playback is unaffected.
export QT_LOGGING_RULES="${QT_LOGGING_RULES:-qt.multimedia*=false}"
if [ "$#" -eq 0 ]; then
  set -- Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou
fi
exec uv run manim-slides present "$@"
