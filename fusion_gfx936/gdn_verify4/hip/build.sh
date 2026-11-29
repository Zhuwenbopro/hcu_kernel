#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
compiler=${HIPCC:-/opt/dtk/bin/hipcc}
artifact=$(mktemp "$PWD/.own_gdn.XXXXXX.so")
trap 'rm -f "$artifact"' EXIT
"$compiler" --offload-arch=gfx936 -O3 -ffp-contract=off -fPIC -shared -x hip own_gdn.hip -o "$artifact"
chmod 755 "$artifact"
mv -f "$artifact" own_gdn.so
