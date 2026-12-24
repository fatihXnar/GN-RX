#!/usr/bin/env bash
# Reproduce the experiments of the paper on a 12 GB GPU. Takes several days; see --estimate.
# First:  python scripts/setup_competitors.py      (once: the code of the two trained competitors)
#         ./reproduce_12gb.sh --check                 (is everything there?)
#         ./reproduce_12gb.sh --smoke                 (a short rehearsal of every kind of job)
# After any stop (power failure, restart, Ctrl+C) give the same command again: it goes on where it stopped.
# Messages: runs/repro_12gb/run.log, summary.txt and logs/. Other options: --list, --stages gnrx eval, --only.
# Left out on this profile (GPU memory): GN-RX on KolektorSDD and its evaluations.
# Over SSH start it in tmux, or with nohup: nohup ./reproduce_12gb.sh > run.txt 2>&1 &
# The Python: that of the active environment, or PYTHON=<path>. BOZIC_PY and SSN_PY: other environments of the competitors.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then PYTHON=$(command -v python || command -v python3); fi
exec "$PYTHON" scripts/reproduce.py --profile 12gb ${BOZIC_PY:+--bozic-python "$BOZIC_PY"} ${SSN_PY:+--ssn-python "$SSN_PY"} "$@"
