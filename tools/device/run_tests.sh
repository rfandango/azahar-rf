#!/bin/bash
# run_tests.sh TESTS [arguments for the tests...]
#
# Runs the unit tests (src/tests, built for arm64 as the `tests` target of the Android native
# build) on a device, from its shell. Touches no app and no game: the binary is pushed to
# /data/local/tmp/azahar-tests, run there and its summary printed. A run takes seconds.
#
#   ANDROID_SERIAL   the device, as `adb devices` names it. Has to be set: with none, adb
#                    takes whatever device happens to be connected.
#   ADB              the adb to use (default: adb on the PATH)
#   TESTS_TIMEOUT    seconds the run may take (default 300)
#
# Arguments after the binary go to it as they are, e.g. a test's name or "[video_core]".
# Exit status: that of the tests; 2 where nothing was run.
set -u
TESTS=${1:-}
[ -n "$TESTS" ] && [ -f "$TESTS" ] || { echo "run_tests.sh TESTS [arguments...]: no such file '$TESTS'"; exit 2; }
shift
[ -n "${ANDROID_SERIAL:-}" ] || { echo "ANDROID_SERIAL is not set: not run"; exit 2; }
ADB=${ADB:-adb}
state=$("$ADB" -s "$ANDROID_SERIAL" get-state 2> /dev/null | tr -d '\r')
[ "$state" = "device" ] || { echo "device '$ANDROID_SERIAL' is not reachable (state: ${state:-none}): not run"; exit 2; }
level=$("$ADB" -s "$ANDROID_SERIAL" shell dumpsys battery < /dev/null | tr -d '\r' | sed -n 's/^ *level: *//p')
case "$level" in
    ''|*[!0-9]*) echo "battery level not known: not run"; exit 2 ;;
esac
[ "$level" -ge 15 ] || { echo "battery at $level%: not run"; exit 2; }
DIR=/data/local/tmp/azahar-tests
"$ADB" -s "$ANDROID_SERIAL" shell "mkdir -p $DIR" < /dev/null
"$ADB" -s "$ANDROID_SERIAL" push "$TESTS" "$DIR/tests" < /dev/null | tail -n 1
# (each argument quoted for the device's shell)
args=""
for a in "$@"; do
    args="$args '$(printf '%s' "$a" | sed "s/'/'\\\\''/g")'"
done
"$ADB" -s "$ANDROID_SERIAL" shell "chmod 755 $DIR/tests; cd $DIR && HOME=$DIR TMPDIR=$DIR timeout ${TESTS_TIMEOUT:-300} ./tests $args; echo \"tests exit \$?\"" < /dev/null | tr -d '\r' > "${TMPDIR:-/tmp}/azahar-tests.out"
tail -n 25 "${TMPDIR:-/tmp}/azahar-tests.out"
status=$(sed -n 's/^tests exit //p' "${TMPDIR:-/tmp}/azahar-tests.out" | tail -n 1)
exit "${status:-2}"
