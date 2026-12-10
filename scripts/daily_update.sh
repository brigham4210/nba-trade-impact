#!/usr/bin/env bash
# Daily update: download the newest games, rebuild this season, regenerate trade_ui.html,
# and push it to GitHub if the data changed. Run by the systemd timer in scripts/systemd/,
# or by hand:  scripts/daily_update.sh
# (GitHub-hosted Actions can't do this: stats.nba.com blocks GitHub's servers.)
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>models/.daily_update.lock
flock -n 9 || { echo "another update is running"; exit 0; }
echo "=== $(date '+%F %T') daily update"

.venv/bin/python -c "from nti import simulate as s; s.refresh_current()"
.venv/bin/python -m nti.export_html

# The file records when it was made; only commit when something else changed.
if git diff --quiet -- trade_ui.html || .venv/bin/python - <<'PY'
import re, subprocess, sys
strip = lambda s: re.sub(r'"made":"[^"]*"', "", s)
old = subprocess.run(["git", "show", "HEAD:trade_ui.html"], capture_output=True, text=True).stdout
sys.exit(0 if strip(old) == strip(open("trade_ui.html", encoding="utf-8").read()) else 1)
PY
then
  git checkout -- trade_ui.html
  echo "no new games; nothing to push"
  exit 0
fi
latest=$(grep -o '"latest_game":"[0-9-]*"' trade_ui.html | head -1 | cut -d'"' -f4)
git add trade_ui.html
git commit -q -m "Daily data update: games through $latest"
git push -q
echo "pushed trade_ui.html (games through $latest)"
