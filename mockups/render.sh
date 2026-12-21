#!/usr/bin/env bash
# Render mockup HTML files to PNG (2x scale). Usage: ./render.sh [name ...]   (default: all)
# Needs Node and Playwright's Chromium (npx playwright install chromium).
cd "$(dirname "$0")"
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(01-clear-path 02-mission-control 03-pipeline-canvas 04-lab-notebook 05-workbench-ide 06-focus)
for n in "${names[@]}"; do
  extra=()
  [ "$n" = "04-lab-notebook" ] && extra=(--full-page)
  npx --yes playwright screenshot --device="Desktop Chrome HiDPI" --viewport-size=1600,1000 \
    --wait-for-timeout=2500 "${extra[@]}" "file:///$(pwd -W 2>/dev/null || pwd)/src/$n.html" "$n.png" | tail -1
done
