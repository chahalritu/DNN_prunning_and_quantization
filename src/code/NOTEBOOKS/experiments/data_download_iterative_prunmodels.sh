#!/bin/sh
# Modified to accept an external data source and reuse existing downloads.
set -eu
mkdir -p data
if [ -s data/archive.zip ]; then
    exit 0
fi
: "${PRUNING_DATA_URL:?Set PRUNING_DATA_URL to a trusted dataset ZIP URL or provide data/archive.zip}"
temp_file=$(mktemp data/archive.XXXXXX)
trap 'rm -f "$temp_file"' EXIT
curl --fail --location --output "$temp_file" -- "$PRUNING_DATA_URL"
mv "$temp_file" data/archive.zip
