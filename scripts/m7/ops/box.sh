#!/usr/bin/env bash
# Run a command on the M7 box over vast.ai's SSH proxy, retrying: the proxy sometimes drops a connection (exit 255) or
# refuses the key for a few seconds ("Permission denied (publickey)"), which silently lost commands in Phase 1.
# -i: stdin is buffered first so a retry resends it (copy a file: box.sh -i 'cat > path' < file); without -i, ssh gets
# no stdin (a caller's never-closing stdin would hang a read). Banner lines dropped.
#   box.sh [-i] 'command'        env: SSH_PORT=22 SSH_HOST=root@box.example SSH=ssh RETRY_S=3
in=$(mktemp); trap 'rm -f "$in"' EXIT
[ "$1" = -i ] && { cat > "$in"; shift; }
for i in 1 2 3 4 5 6; do
  "${SSH:-ssh}" -o BatchMode=yes -o ConnectTimeout=20 -p "${SSH_PORT:-22}" "${SSH_HOST:-root@box.example}" "$1" < "$in" 2>"$in.err"
  rc=$?
  [ $rc -ne 255 ] && { grep -v "^Welcome to vast.ai\|^Have fun\|^AI agents:" "$in.err" >&2; rm -f "$in.err"; exit $rc; }
  sleep $((i * ${RETRY_S:-3}))
done
echo "box.sh: ssh failed 6 times: $(tail -1 "$in.err")" >&2; rm -f "$in.err"; exit 255
