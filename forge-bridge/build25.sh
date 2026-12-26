#!/bin/bash
# JDK 25 build into out25/ (out/ stays the JDK 17 build): every patch-src file plus src/forge/azbridge.
set -e
cd "$(dirname "$0")"
J25=/c/Users/nadav/Documents/jdk-25/bin
F="C:/Users/nadav/Documents/Forge-2.0.14"
rm -rf out25 && mkdir -p out25
find patch-src src/forge/azbridge -name "*.java" > "$TEMP/src25.txt"
"$J25/javac" --release 25 --add-modules jdk.incubator.vector -nowarn -encoding UTF-8 \
  -cp "$F/forge-gui-desktop-2.0.14-SNAPSHOT-jar-with-dependencies.jar;$F/lib/*" -d out25 "@$TEMP/src25.txt"
cp -r out/res out25/ 2>/dev/null || true
echo "built $(find out25 -name '*.class' | wc -l) classes into out25"
