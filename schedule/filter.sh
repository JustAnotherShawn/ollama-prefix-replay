#!/bin/bash
set -eu
awk '/^(CASE|PLAN|GUARD|DISK|PASS|--- PASS: Test)/ {print} /WARN failed to restore cache, freeing all caches/ {print "WARN restore_failed",$NF}' "$1"
