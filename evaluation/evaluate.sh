#!/bin/bash
set -eu
exec python "$(dirname "$0")/evaluation_metrics.py" "$@"
