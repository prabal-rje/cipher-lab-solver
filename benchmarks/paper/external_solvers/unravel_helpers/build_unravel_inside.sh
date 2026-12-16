#!/usr/bin/env bash
set -euo pipefail

TARBALL_DIR="${1:-/opt/unravel/tarballs}"
BUILD_DIR="${2:-/opt/unravel/src}"

TARBALL="$(ls "${TARBALL_DIR}"/unravel*.tar* 2>/dev/null | head -n 1 || true)"
if [[ -z "${TARBALL}" ]]; then
    echo "ERROR: No unravel*.tar* archive found in ${TARBALL_DIR}" >&2
    echo "Download manually after accepting the RWTH UNRAVEL License at:" >&2
    echo "  http://www-i6.informatik.rwth-aachen.de/unravel/" >&2
    exit 1
fi

echo "==> Extracting ${TARBALL} into ${BUILD_DIR}"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
tar -xf "${TARBALL}" -C "${BUILD_DIR}" --strip-components=1

cd "${BUILD_DIR}"

echo "==> Running ./autogen.sh"
./autogen.sh

CXXFLAGS="${CXXFLAGS:--O3 -std=gnu++11 -DKENLM_MAX_ORDER=8}"
CPPFLAGS="${CPPFLAGS:--I/usr/local/include}"
LDFLAGS="${LDFLAGS:--L/usr/local/lib}"

echo "==> Running ./configure"
./configure \
    CXXFLAGS="${CXXFLAGS}" \
    CPPFLAGS="${CPPFLAGS}" \
    LDFLAGS="${LDFLAGS}" \
    ${EXTRA_CONFIGURE_ARGS:-}

if [[ -d codec ]]; then
    echo "==> Building codec/"
    make -C codec -j"$(nproc)"
fi

echo "==> Building UNRAVEL (det_unravel / em_unravel)"
make -j"$(nproc)"

echo "==> Build complete. Binaries found:"
find "${BUILD_DIR}" -maxdepth 3 -type f -executable -name "*unravel*" -print
