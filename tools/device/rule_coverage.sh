#!/bin/bash
# rule_coverage.sh [NAME...]: starts and closes each game of rule_coverage.txt (or those named)
# on an Android device, about 80 seconds per game, and checks its "Work rules, a frame" line
# against the table. Stops on a crash, user touch, low battery, or failed check.
#
# Required environment:
#   ANDROID_SERIAL   device serial as `adb devices` names it (refused if empty)
#   ROM_DIR          directory on the device holding the ROM files (e.g. /sdcard/Documents/ROMs/n3ds)
#   ROM_TREE_URI     SAF document tree URI for ROM_DIR (without trailing filename)
#
# Optional environment:
#   ADB              adb binary (default: adb)
#   PKG              package name (default: io.github.rfandango.azahar)
#   USER_DIR         app user folder on device (default: /sdcard/Documents/Azahar RF)
#   OUT_DIR          local directory for pulled logs/screenshots (default: /tmp/azahar-coverage)
#   RUN_SECS         seconds to run after boot/inputs (default: 25)
#
# Usage:
#   tools/device/rule_coverage.sh --list
#   ANDROID_SERIAL=... ROM_DIR=... ROM_TREE_URI=... tools/device/rule_coverage.sh kiu mgs mh4u
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
TABLE="$HERE/rule_coverage.txt"
if [ "${1:-}" = "--list" ]; then
    grep -v '^#' "$TABLE"
    exit 0
fi

[ -n "${ANDROID_SERIAL:-}" ] || { echo "ANDROID_SERIAL is not set: not run"; exit 2; }
[ -n "${ROM_DIR:-}" ] || { echo "ROM_DIR is not set: not run"; exit 2; }
[ -n "${ROM_TREE_URI:-}" ] || { echo "ROM_TREE_URI is not set: not run"; exit 2; }

ADB=${ADB:-adb}
PKG=${PKG:-io.github.rfandango.azahar}
USER_DIR=${USER_DIR:-/sdcard/Documents/Azahar RF}
OUT_DIR=${OUT_DIR:-/tmp/azahar-coverage}
RUN_SECS=${RUN_SECS:-25}

adb_sh() { "$ADB" -s "$ANDROID_SERIAL" shell "$@" < /dev/null | tr -d '\r'; }

state=$("$ADB" -s "$ANDROID_SERIAL" get-state 2> /dev/null | tr -d '\r')
[ "$state" = "device" ] || { echo "device '$ANDROID_SERIAL' is not reachable (state: ${state:-none})"; exit 2; }

level=$(adb_sh dumpsys battery | sed -n 's/^ *level: *//p' | head -n 1)
case "$level" in
    ''|*[!0-9]*) echo "battery level not known: not run"; exit 2 ;;
esac
[ "$level" -ge 15 ] || { echo "battery at $level% (<15%): not run"; exit 2; }

cleanup() {
    adb_sh "am force-stop $PKG; setprop debug.azahar.experiment 0; setprop debug.azahar.load_state 0; settings put system screen_off_timeout 60000" > /dev/null 2>&1 || true
}
trap cleanup EXIT

trim() { echo "$1" | sed -E 's/^ +//; s/ +$//'; }
touched() { adb_sh "dumpsys power | grep -m1 -o 'lastUserActivityTime=[0-9]*'"; }
alive() { [ -n "$(adb_sh pidof "$PKG")" ]; }
game_focused() {
    alive || return 1
    adb_sh "dumpsys window displays" | awk '/Display: mDisplayId=0/,/Display: mDisplayId=1/' | grep -q "mCurrentFocus=.*$PKG.*EmulationActivity"
}
press_in_game() {
    local code=$1
    game_focused || return 3
    adb_sh "input keyevent $code" > /dev/null
}

theirs() {
    trap - EXIT
    adb_sh "setprop debug.azahar.experiment 0; setprop debug.azahar.load_state 0; settings put system screen_off_timeout 60000" > /dev/null 2>&1 || true
    echo "== $1: device was touched externally, stopping (game left as is)"
    echo "== $good of $total as expected before stopping"
    exit 2
}

adb_sh "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; settings put system screen_off_timeout 1800000" > /dev/null 2>&1 || true
cleanup

LIST=$(adb_sh "ls \"$ROM_DIR\"")
want=" $* "
total=0
good=0
mark=""

while IFS='|' read -r name word boot slot presses rule least scene; do
    name=$(trim "$name")
    [ -z "$name" ] && continue
    case "$name" in \#*) continue ;; esac
    if [ "$want" != "  " ] && [ "${want/ $name /}" = "$want" ]; then
        continue
    fi
    word=$(trim "$word"); boot=$(trim "$boot"); slot=$(trim "$slot"); presses=$(trim "$presses")
    rule=$(trim "$rule"); least=$(trim "$least")

    [ -z "$mark" ] || [ "$mark" = "$(touched)" ] || theirs "$name"
    total=$((total + 1))

    rom=$(printf '%s\n' "$LIST" | grep -i -F -m1 -- "$word")
    [ -n "$rom" ] || { echo "== $name: NO ROM matching '$word' in $ROM_DIR"; continue; }

    enc=$(python3 -c 'import sys, os, urllib.parse; print(urllib.parse.quote(os.fsencode(sys.argv[1]), safe="()"))' "$rom")
    uri="${ROM_TREE_URI}%2F${enc}"

    adb_sh "am force-stop $PKG; setprop debug.azahar.load_state 0" > /dev/null
    sleep 0.5
    adb_sh "am start -a android.intent.action.VIEW -t application/octet-stream -d \"$uri\" -n $PKG/org.citra.citra_emu.activities.EmulationActivity" > /dev/null

    gone=""
    if [ "$slot" != "0" ]; then
        sleep "$boot"
        alive || gone=1
        if [ -z "$gone" ]; then
            adb_sh "setprop debug.azahar.load_state $slot" > /dev/null
            sleep 5
        fi
    else
        sleep "$boot"
        alive || gone=1
    fi

    for step in $presses; do
        [ -z "$gone" ] || break
        press_in_game "${step%%:*}" || { gone=1; break; }
        sleep "${step#*:}"
    done

    mark=$(touched)
    t0=$(date +%s)
    while [ -z "$gone" ] && [ $(( $(date +%s) - t0 )) -lt "$RUN_SECS" ]; do
        sleep 3
        alive || { gone=1; break; }
    done

    out_dir="$OUT_DIR/$name"
    mkdir -p "$out_dir"
    [ -z "$gone" ] && "$ADB" -s "$ANDROID_SERIAL" exec-out screencap -p < /dev/null > "$out_dir/shot.png"
    [ "$mark" = "$(touched)" ] || theirs "$name"
    cleanup

    rm -f "$out_dir/azahar_log.txt"
    "$ADB" -s "$ANDROID_SERIAL" pull "$USER_DIR/log/azahar_log.txt" "$out_dir/" < /dev/null > /dev/null 2>&1 || true
    log_file="$out_dir/azahar_log.txt"

    if [ -n "$gone" ]; then
        echo "== $name: EMULATOR EXITED, stopping"
        grep -a -m2 -E "Fatal signal|FATAL EXCEPTION" "$log_file" 2> /dev/null | cut -c1-200 || true
        break
    fi

    line=$(grep -a "Work rules, a frame:" "$log_file" | tail -1 | sed -E 's/^.*Work rules, a frame: //')
    wrong=$(grep -a -c "turned out to be needed" "$log_file" || true)
    crash=$(grep -a -c -E "Fatal signal|FATAL EXCEPTION|Assertion|VK_ERROR|DEVICE_LOST|Reason: PANIC|exception_handler.cpp:LogException" "$log_file" || true)
    draws=$(echo "$line" | sed -E 's/^([0-9]+) draws.*$/\1/')
    got=$(echo "$line" | tr ';' '\n' | grep -F "'$rule'" | sed -E "s/^.*' ([0-9]+) draws.*$/\1/")
    share=""
    case "$draws$got" in *[!0-9]*|"") ;; *) [ "$draws" -gt 0 ] && share=$(( got * 100 / draws )) ;; esac

    verdict="as expected"
    if [ -z "$line" ]; then
        verdict="NO 'Work rules' LINE IN THE LOG"
    elif [ "$crash" != "0" ]; then
        verdict="CRASH LINES IN THE LOG"
    elif [ "$rule" = "-" ]; then
        any=$(echo "$line" | sed -E 's/^.*of them left out ([0-9]+),.*$/\1/')
        [ "${any:-0}" != "0" ] && verdict="NEW: $any draws/frame left out, table says none"
    elif [ -z "$share" ] || [ "$share" -lt "$least" ]; then
        verdict="LESS THAN TABLE: '$rule' left out ${got:-none} of ${draws:-?} draws (${share:-?}%, expected >=$least%)"
    else
        verdict="as expected ($share% by '$rule', expected >=$least%)"
    fi

    case "$verdict" in "as expected"*) good=$((good + 1)) ;; esac
    echo "== $name: $verdict | wrong guesses $wrong"
    echo "   $line" | cut -c1-300
done < "$TABLE"

cleanup
trap - EXIT
echo "== $good of $total as expected"
[ "$good" = "$total" ]
