#!/usr/bin/env bash
# Download the run records from the Zenodo archive (10.5281/zenodo.22124598), verify the SHA-256
# checksum of every file listed in scripts/records.sha256 and unpack them into records/.
#
#   scripts/fetch_records.sh            download from Zenodo
#   scripts/fetch_records.sh FOLDER     use archive files that are already in FOLDER
set -euo pipefail
cd "$(dirname "$0")/.."
LOCAL=${1:-}
mkdir -p records
while read -r expected name; do
  if [ -n "$LOCAL" ]; then
    file="$LOCAL/$name"
  else
    file="$name"
    # the file is looked up by name in the latest version first, then in every version of the archive
    url=$(python3 - "$name" <<'EOF'
import json, sys, urllib.request

name = sys.argv[1]
api = "https://zenodo.org/api/records"
for query in ("/22124598/versions/latest", "?q=conceptrecid:22124598&all_versions=true&size=50"):
    with urllib.request.urlopen(api + query) as response:
        data = json.load(response)
    for record in data["hits"]["hits"] if "hits" in data else [data]:
        for f in record.get("files", []):
            if f["key"] == name:
                print(f["links"]["self"])
                sys.exit(0)
sys.exit(f"{name} not found in the Zenodo archive")
EOF
)
    curl -sSL -o "$file" "$url"
  fi
  digest=$(python3 -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" "$file")
  if [ "$digest" != "$expected" ]; then
    echo "$name: checksum mismatch ($digest)" >&2
    exit 1
  fi
  echo "$name: checksum OK"
  unzip -q -o "$file" -d records
  if [ -z "$LOCAL" ]; then rm "$file"; fi
done < scripts/records.sha256
echo "records/ ready: $(find records -name manifest.json | wc -l) run manifests"
