#!/bin/sh
# The 0xda escape protocol, end to end on the userspace side, without any kernel module.
set -e
cd "$(dirname "$0")/.."
gcc -O1 -Ilibocuda -o /tmp/esc_client_test tests/ocuda_escape_client_test.c libocuda/ocuda_escape_client.c
/tmp/esc_client_test
