#!/usr/bin/env bash
# Install the pinned Doxygen release binary on a CI runner.
#
# A download can return a body that is not the archive while curl reports no
# error. So every download is checked against the pinned SHA-256 before it is
# unpacked. The GitHub release and doxygen.nl carry the same file; when one
# fails, the other is tried, and the pair is tried again after a pause.
#
# To move to another release, change `version` and `sha256` together. GitHub
# shows the SHA-256 of each file on the release page.

set -euo pipefail

version=1.16.1
sha256=a56f885d37e3aae08a99f638d17bbb381224c03a878d9e2dda4f9fa4baf1d8bd

archive="doxygen-$version.linux.bin.tar.gz"
urls=(
  "https://github.com/doxygen/doxygen/releases/download/Release_${version//./_}/$archive"
  "https://www.doxygen.nl/files/$archive"
)
rounds=3

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

# Download one URL and keep the file only when its SHA-256 is the pinned one.
fetch() {
  local url=$1 actual
  echo "Downloading $url"
  if ! curl -fsSL --connect-timeout 20 --max-time 120 -o "$workdir/$archive" "$url"; then
    echo "::warning::Doxygen download failed: $url"
    return 1
  fi
  actual=$(sha256sum "$workdir/$archive" | cut -d' ' -f1)
  if [[ "$actual" != "$sha256" ]]; then
    echo "::warning::Doxygen download has SHA-256 $actual, expected $sha256: $url"
    return 1
  fi
}

# Try every source in turn, for a few rounds, until one download is good.
download() {
  local round url
  for ((round = 1; round <= rounds; round++)); do
    if ((round > 1)); then
      sleep $(((round - 1) * 15))
    fi
    for url in "${urls[@]}"; do
      if fetch "$url"; then
        return 0
      fi
    done
  done
  return 1
}

if ! download; then
  echo "::error::Doxygen $version could not be downloaded from any source"
  exit 1
fi

tar -xzf "$workdir/$archive" -C "$workdir"
sudo install -m 0755 "$workdir/doxygen-$version/bin/doxygen" /usr/local/bin/doxygen
doxygen --version
