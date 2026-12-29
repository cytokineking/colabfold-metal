#!/bin/bash
# mac-check.sh: one check of #35, #59, #60 and the output follow-up together. Run it in this checkout; send back mac-check.log.
cd "$(dirname "$0")" || exit 1; L=mac-check.log; : > $L; bad=0
say(){ echo "$@" | tee -a $L; }
say "$(git rev-parse --short HEAD) | macOS $(sw_vers -productVersion) | $(sysctl -n machdep.cpu.brand_string) | $(xcodebuild -version 2>/dev/null | tr '\n' ' ')"
step(){ local n=$1; shift; "$@" > mac-check.part 2>&1; local r=$?; cat mac-check.part >> $L; if [ $r = 0 ]; then say "PASS $n"; else say "FAIL $n (code $r)"; tail -n 15 mac-check.part; bad=1; fi; }
step "build" bash build.sh featurise ef2 selftest af2 af3 bioemu2
[ $bad = 0 ] || exit 1
step "self-test" ./cf-selftest
step "pooling, confidence and file writing" bash mac-check-parts.sh --npy-failure
step "ESMFold2 folds" python3 ef2/check_inference.py
grep -E "SKIP|D 48|D=48|max_abs" $L | sort -u
[ $bad = 0 ] && say "ALL PASSED" || say "SOMETHING FAILED: see $L"
exit $bad
