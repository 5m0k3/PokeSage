#!/usr/bin/env bash
# put_secret.sh NAME ENVKEY: send one .env value into the box tmux via read -rs; print only its length on the box.
# The value travels only on SSH stdin (tmux load-buffer), never in a command line.   env: REPO (this repo), SSH, RETRY_S,
# W (tmux target, default m7:0; another window while the runner holds m7:0, e.g. a guard restart)
set -u
W=${W:-m7:0}
cd "${REPO:-$(dirname "$0")/../../..}"
B=("${SSH:-ssh}" -o BatchMode=yes -o ConnectTimeout=20 -p "${SSH_PORT:-22}" "${SSH_HOST:-root@box.example}")
r() { for i in 1 2 3 4; do "${B[@]}" "$@" 2>/dev/null && return 0; sleep "${RETRY_S:-3}"; done; return 1; }
val=$(grep -E "^$2[[:space:]]*=" .env | head -1 | sed -E "s/^[^=]*=[[:space:]]*//; s/[[:space:]]+\$//; s/^'(.*)'\$/\1/; s/^\"(.*)\"\$/\1/")
r "tmux send-keys -t $W C-c; tmux send-keys -t $W 'clear; read -rs $1 && export $1' Enter" || exit 1
sleep 2
printf '%s' "$val" | r "tmux load-buffer -b s - && tmux paste-buffer -d -b s -t $W && tmux send-keys -t $W Enter" || exit 1
sleep 2
r "tmux send-keys -t $W 'x=\${$1}; echo CHECK $1 len=\${#x}' Enter; sleep 2; tmux capture-pane -p -t $W | grep 'CHECK $1' | tail -1"
echo "expected len=${#val}"
