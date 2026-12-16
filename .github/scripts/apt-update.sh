#!/usr/bin/env bash
# Refresh the apt package lists on a CI runner.
#
# The runner image has package sources that no job here installs from, for
# example packages.microsoft.com. When one of them is down, `apt-get update`
# fails although the Ubuntu lists are fresh. So a failed update is tried
# again, and if it still fails the job goes on with a warning. When a list
# that the job needs is really missing, the `apt-get install` that follows
# fails.
#
# `--error-on=any` makes apt report a source that it could not reach as a
# failure, so the update is tried again. Without it apt keeps the old list
# and reports success.

set -uo pipefail

attempts=3

for ((attempt = 1; attempt <= attempts; attempt++)); do
  if ((attempt > 1)); then
    sleep $(((attempt - 1) * 10))
  fi
  if sudo apt-get update --error-on=any; then
    exit 0
  fi
  echo "apt-get update failed (attempt $attempt of $attempts)" >&2
done

echo "::warning::apt-get update failed $attempts times; the job continues with the package lists that did download"
