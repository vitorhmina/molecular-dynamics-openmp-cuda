#!/bin/bash
# Builds the zip to upload to e-learning (final version V1.5), in the format the assignment asks for:
#   <group>/Makefile        single Makefile, builds ./md, 'make run' runs the parallel version
#   <group>/inputdata.txt   read by 'make run'
#   <group>/src/MD.cpp      all source code
#   <group>/report.pdf      2-page IEEE report (+ annexes)
# No executables or other files.  Usage (from the repo root):  bash make_submission.sh
set -euo pipefail
cd "$(dirname "$0")"

GROUP=ae9976_pg64044
FINAL=versions/v1_5_tuned_simd
OUT=submission

if grep -q '\\pending{' docs/report/report.tex; then
  echo "WARNING: docs/report/report.tex still has \\pending{} values (red in the PDF)." >&2
fi
[ -f docs/report/report.pdf ] || { echo "docs/report/report.pdf not found: build the report first" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/$GROUP/src"
cp "$FINAL/Makefile" "$FINAL/inputdata.txt" "$OUT/$GROUP/"
cp "$FINAL/src/MD.cpp" "$OUT/$GROUP/src/"
cp docs/report/report.pdf "$OUT/$GROUP/report.pdf"

(cd "$OUT" && rm -f "$GROUP.zip" && zip -qr "$GROUP.zip" "$GROUP")
echo "created $OUT/$GROUP.zip:"
(cd "$OUT" && unzip -l "$GROUP.zip")
