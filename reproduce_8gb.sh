#!/usr/bin/env bash
# Reproduce the experiments of the paper on an 8 GB GPU. Takes several days; see --estimate.
# First:  python scripts/setup_competitors.py      (once: the code of the two trained competitors)
#         ./reproduce_8gb.sh --check                 (is everything there?)
#         ./reproduce_8gb.sh --smoke                 (a short rehearsal of every kind of job)
# After any stop (power failure, restart, Ctrl+C) give the same command again: it goes on where it stopped.
# Messages: runs/repro_8gb/run.log, summary.txt and logs/. Other options: --list, --stages gnrx eval, --only.
# Left out on this profile (GPU memory): GN-RX on KolektorSDD and its evaluations, and DRAEM unless --force-draem.
# GN-RX only, without the other methods: --practical
# Over SSH start it in tmux, or with nohup: nohup ./reproduce_8gb.sh > run.txt 2>&1 &
# The Python: that of the active environment, or PYTHON=<path>. BOZIC_PY and SSN_PY: other environments of the competitors.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then PYTHON=$(command -v python || command -v python3); fi
exec "$PYTHON" scripts/reproduce.py --profile 8gb ${BOZIC_PY:+--bozic-python "$BOZIC_PY"} ${SSN_PY:+--ssn-python "$SSN_PY"} "$@"
