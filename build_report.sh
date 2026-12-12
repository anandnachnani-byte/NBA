#!/bin/bash
# Rebuilds every figure and table from the cached data, fills the
# {{table_*}} placeholders in the report sources with the Markdown
# tables that eda.py and analysis.py wrote to results/, and renders
# final_report.pdf (report/final.md) and eda.pdf (report/eda.md) with
# pandoc. Pass --no-run to skip re-running eda.py and analysis.py.
set -e
cd "$(dirname "$0")"
if [ "$1" != "--no-run" ]; then
    python eda.py > results/eda_stdout.txt
    python analysis.py > results/analysis_stdout.txt
fi
build() {
    python - "$1" <<'EOF'
import re
import sys
text = open(sys.argv[1]).read()
def fill(match):
    with open('results/' + match.group(1) + '.md') as f:
        return f.read()
open('report/_build.md', 'w').write(re.sub(r'\{\{(table_\w+)\}\}', fill,
                                           text))
EOF
    pandoc report/_build.md -o "$2" --pdf-engine=xelatex --resource-path=.
    rm report/_build.md
    echo "wrote $2"
}
build report/final.md final_report.pdf
build report/eda.md eda.pdf
