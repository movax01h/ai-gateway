#!/bin/sh
# Freshness check for the model boundary. Exit 0 when every result matches what is expected; nonzero otherwise.
# Expected to hold: rule 1 and rule 1b on every path, one run per client.
#   RailsAndChat.cfg, Ide.cfg, Flow.cfg
# Expected to break: what is known and not fixed.
#   KnownException.cfg  the accepted exception: a token minted with the flag off
#   HostingFinding.cfg  open finding: a cached IDE token outlives a change of the hosting switch
#   RetryFinding.cfg    open finding: a slow gateway request calls the model again after its token expired
# Expected to break: one fact in CodeFacts.tla turned wrong, to show the check can fail.
#   StaleCacheKey.cfg   the IDE token cache key loses the policy versions
#   KillSwitch.cfg      DWS stops ending a governed stream at its token's expiry
#   ChatCap.cfg         a chat stream may run for 75 minutes
#   Remint.cfg          the AI Gateway and DWS accept each other's tokens
set -u
: "${TLA2TOOLS:?Set TLA2TOOLS to the path of tla2tools.jar (README.md, Setup)}"
case $TLA2TOOLS in /*) ;; *) TLA2TOOLS="$PWD/$TLA2TOOLS";; esac
JAVA=${JAVA:-java}
[ -f "$TLA2TOOLS" ] || { echo "error: TLA2TOOLS is $TLA2TOOLS, which isn't a file (README.md, Setup)"; exit 2; }
"$JAVA" -version > /dev/null 2>&1 || { echo "error: can't run $JAVA; Java 11 or later is needed (README.md, Setup)"; exit 2; }
cd "$(dirname "$0")"
tmp=${TMPDIR:-/tmp}
out=$(mktemp -d "${tmp%/}/boundary-freshness.XXXXXX") || { echo "error: can't make a temporary directory in $tmp"; exit 2; }
status=0
for pair in RailsAndChat:holds Ide:holds Flow:holds KnownException:breaks HostingFinding:breaks \
  RetryFinding:breaks StaleCacheKey:breaks KillSwitch:breaks ChatCap:breaks Remint:breaks; do
  name=${pair%%:*}; want=${pair##*:}
  "$JAVA" -cp "$TLA2TOOLS" tlc2.TLC -config "$name.cfg" -metadir "$out/$name" -workers auto \
    Rule1Freshness.tla > "$out/$name.log" 2>&1
  case $? in 0) got=holds;; 12) got=breaks;; *) got=error;; esac
  rm -rf "${out:?}/$name"
  if [ "$got" = "$want" ]; then verdict=ok; else verdict=UNEXPECTED; status=1; fi
  echo "$verdict  $name: $got (expected $want)"
done
echo "TLC output, with the path to each broken rule: $out/<config>.log"
exit $status
