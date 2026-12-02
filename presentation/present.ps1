# Present the talk on Windows. Run from anywhere:  presentation/present.ps1   (or with scene names)
#
# Windows counterpart of present.sh. The GNOME workaround there is not needed on Windows.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
# Silence Qt Multimedia's per-clip decoder logs; they're informational, and playback is unaffected.
if (-not $env:QT_LOGGING_RULES) { $env:QT_LOGGING_RULES = "qt.multimedia*=false" }
$scenes = $args
if ($scenes.Count -eq 0) {
    $scenes = @("Title", "TheGame", "WhyRL", "TheGoal", "SameReward", "RewardAttempts", "IteratedLearning", "LanguageGrows", "HearTheDifference", "Lessons", "ThankYou")
}
uv run manim-slides present @scenes
exit $LASTEXITCODE
