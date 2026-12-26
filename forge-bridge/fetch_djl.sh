#!/usr/bin/env bash
# D1-c2: pull DJL PyTorch runtime jars into forge-bridge/lib/.
# We deliberately stay off Maven/Gradle to keep the toolchain to javac + java.
#
# Skips slf4j-api (Forge already ships it -- adding a second copy risks classpath conflicts).
# Native PyTorch binaries are auto-downloaded by DJL at runtime; we only ship the JVM jars.
set -e
LIB="$(dirname "$0")/lib"
mkdir -p "$LIB"

# groupId:artifactId:version, no slf4j-api (already in the Forge fat jar).
JARS=(
  "ai.djl:api:0.36.0"
  "ai.djl.pytorch:pytorch-engine:0.36.0"
  "ai.djl.pytorch:pytorch-jni:2.7.1-0.36.0"
  "com.google.code.gson:gson:2.13.1"
  "net.java.dev.jna:jna:5.17.0"
  "org.apache.commons:commons-compress:1.27.1"
)
BASE="https://repo1.maven.org/maven2"

for coord in "${JARS[@]}"; do
  IFS=':' read -r g a v <<< "$coord"
  gpath="${g//./\/}"
  jar="$a-$v.jar"
  out="$LIB/$jar"
  if [ -f "$out" ]; then
    echo "  [skip] $jar"
    continue
  fi
  url="$BASE/$gpath/$a/$v/$jar"
  echo "  [get ] $jar"
  curl -sSL -o "$out" "$url" || { echo "FAILED: $url"; exit 1; }
done
echo "Jars in $LIB:"
ls -la "$LIB"/*.jar
