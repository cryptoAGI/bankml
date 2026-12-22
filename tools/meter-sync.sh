#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# meter-sync.sh <DeltaVerse checkout>: the meter's two homes must hold the same files (docs/modules/meter.md).
D=${1:-$HOME/DeltaVerse}; B=$(cd "$(dirname "$0")/.." && pwd); bad=0
cmp -s "$B/hf/space/meter.js" "$D/contract.deployer/meter.js" || { echo "meter.js differs: $B/hf/space/meter.js vs $D/contract.deployer/meter.js"; bad=1; }
cmp -s "$B/tools/diag.mjs" "$D/scripts/diag.mjs" || { echo "diag.mjs differs: $B/tools/diag.mjs vs $D/scripts/diag.mjs"; bad=1; }
[ $bad = 0 ] && echo "the meter's two homes hold the same files"; exit $bad
