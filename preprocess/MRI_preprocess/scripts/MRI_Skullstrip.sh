#!/bin/bash
set -eu
exec python "$(dirname "$0")/../../__main__.py" "$@"
