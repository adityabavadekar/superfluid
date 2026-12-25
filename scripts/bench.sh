#!/bin/sh
# Run an existing binary against an isolated, repeatable X11 desktop.
# Usage: uv run sh scripts/bench.sh path/to/binary before [--no-dedup]
set -eu
binary=$(realpath "$1")
out="scratch/bench/$2"
shift 2
mkdir -p "$out"
for n in 1 2 3; do
  xvfb-run -a -s '-screen 0 1920x1080x24 -nolisten tcp' sh -ec '
    unset WAYLAND_DISPLAY
    export XDG_SESSION_TYPE=x11
    xsetroot -solid "#333333"
    # Fixed text density and colors; no user windows or network resources.
    awk "BEGIN{for(i=1;i<=52;i++) print i, \"   Superfluid  |  CAPTURE   ENCODED   CLIENT_SEND   SERVER_RECEIVE   ACK   DECISION_START   ACTION_DONE   1920x1080   30 FPS\"}" |
      xmessage -file - -center -geometry 1160x850 -bg "#171717" -fg white &
    sleep 0.5
    bin=$1
    shift
    exec "$bin" --port 0 --seconds 10 --decision-ms 500 --jsonl "$@"
  ' bench "$binary" "$@" > "$out/$n.jsonl"
done
