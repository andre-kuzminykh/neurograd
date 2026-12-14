#!/bin/sh
# Neuronium on Linux or macOS in one command:
#
#   curl -fsSL https://raw.githubusercontent.com/andre-kuzminykh/neurograd/main/install.sh | sh
#
# It needs Python 3.10 or later, and writes only to ~/.neuronium-app (the program), ~/.local/bin/neuronium (the
# command) and the agent's folder (~/neuronium). Then it asks a few questions (`neuronium setup`): a model, web
# search, voice messages, your Telegram bot. Run it again to update; your settings and keys stay.
# NEURONIUM_REF picks a branch or tag; NEURONIUM_AGENT another folder; NEURONIUM_NO_SETUP=1 skips the questions.
set -eu

REPO="${NEURONIUM_REPO:-andre-kuzminykh/neurograd}"
REF="${NEURONIUM_REF:-main}"
SOURCE="${NEURONIUM_SOURCE:-https://codeload.github.com/$REPO/tar.gz/$REF}"
APP="${NEURONIUM_APP:-$HOME/.neuronium-app}"
AGENT="${NEURONIUM_AGENT:-$HOME/neuronium}"
BIN="${NEURONIUM_BIN:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }
fail() { printf 'neuronium install: %s\n' "$*" >&2; exit 1; }

PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 &&
     "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$(command -v "$c")"
    break
  fi
done
[ -n "$PY" ] || fail "Python 3.10 or later is needed. Ubuntu/Debian: sudo apt install python3 python3-venv; macOS: brew install python (or python.org)"

say "Installing Neuronium ($("$PY" --version 2>&1)) into $APP"
if [ ! -x "$APP/bin/python" ]; then
  "$PY" -m venv "$APP" >/dev/null 2>&1 || fail "cannot make a virtual environment. Ubuntu/Debian: sudo apt install python3-venv"
fi
"$APP/bin/python" -m pip install --quiet --disable-pip-version-check --upgrade \
  "neuronium[pdf] @ $SOURCE#subdirectory=neuronium" || fail "pip could not install Neuronium from $SOURCE"

mkdir -p "$BIN" "$AGENT"
ln -sf "$APP/bin/neuronium" "$BIN/neuronium"
cd "$AGENT"
[ -d .neuronium ] || "$APP/bin/neuronium" init . >/dev/null
say "Installed: $("$APP/bin/neuronium" --version). The agent's folder: $AGENT"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) say "Add $BIN to your PATH:  echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.profile  (then open a new terminal)" ;;
esac

if [ "${NEURONIUM_NO_SETUP:-}" = 1 ] || ! (: < /dev/tty) 2>/dev/null; then
  say "Next:  cd $AGENT && neuronium setup"
  exit 0
fi
exec "$APP/bin/neuronium" setup < /dev/tty
