#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JDK_BIN="${JDK_BIN:-/opt/homebrew/opt/openjdk/bin}"
JAVAC="${JDK_BIN}/javac"
JAR="${JDK_BIN}/jar"

if [[ ! -x "$JAVAC" || ! -x "$JAR" ]]; then
  echo "error: javac/jar not found under JDK_BIN=${JDK_BIN}" >&2
  exit 1
fi

ORACLE_DIR="${REPO_ROOT}/oracle_jars"
mkdir -p "$ORACLE_DIR"

BUILD_B5="${ORACLE_DIR}/.build_beagle5"
BUILD_B4="${ORACLE_DIR}/.build_beagle4"

cleanup() {
  rm -rf "$BUILD_B5" "$BUILD_B4" "${ORACLE_DIR}/.tmp_b5" "${ORACLE_DIR}/.tmp_b4"
}
trap cleanup EXIT

rm -rf "$BUILD_B5" "$BUILD_B4"
mkdir -p "$BUILD_B5" "$BUILD_B4"

echo "[build_oracles] Compiling beagle5..."
find "${REPO_ROOT}/beagle5" -name '*.java' | sort > "${BUILD_B5}/sources.txt"
"$JAVAC" -encoding UTF-8 -d "$BUILD_B5" "@${BUILD_B5}/sources.txt"
rm -f "${BUILD_B5}/sources.txt"

"$JAR" cfe "${ORACLE_DIR}/beagle5.jar" main.Main -C "$BUILD_B5" .
"$JAR" cfe "${ORACLE_DIR}/bref3.jar" bref.Bref3 -C "$BUILD_B5" .
"$JAR" cfe "${ORACLE_DIR}/unbref3.jar" bref.UnBref3 -C "$BUILD_B5" .

echo "[build_oracles] Compiling beagle4..."
find "${REPO_ROOT}/beagle4" -name '*.java' | sort > "${BUILD_B4}/sources.txt"
"$JAVAC" -encoding UTF-8 -d "$BUILD_B4" "@${BUILD_B4}/sources.txt"
rm -f "${BUILD_B4}/sources.txt"

"$JAR" cfe "${ORACLE_DIR}/beagle4.jar" main.Main -C "$BUILD_B4" .

echo "[build_oracles] Built:"
ls -lh "${ORACLE_DIR}/beagle5.jar" "${ORACLE_DIR}/bref3.jar" "${ORACLE_DIR}/unbref3.jar" "${ORACLE_DIR}/beagle4.jar"
