@echo off
setlocal enabledelayedexpansion
rem Resolve the Forge install to build against.
rem
rem *** DO NOT ADD A SILENT FALLBACK BETWEEN INSTALLS. ***
rem This used to be "FORGE_HOME, else ..\Forge, else %USERPROFILE%\Documents\Forge", taking the
rem first hit. With two installs present (Documents\Forge and Documents\Forge-2.0.14) a shell that
rem happened not to export FORGE_HOME silently compiled against the OTHER version: 50 errors about
rem tuckCardsViaMulligan / ColorSet.C / MagicColor.Color that look like broken source but are an
rem API mismatch. The launchers export FORGE_HOME, so this only bites interactive/scripted builds --
rem i.e. exactly when someone is changing bridge code and least wants a confusing failure.
rem Worse than the noisy case is the quiet one: had the APIs happened to line up, this would have
rem produced classes built against a Forge the games never run on.
rem So: FORGE_HOME wins outright, and otherwise we refuse to choose when the answer is ambiguous.
set FORGE_JAR=
set CAND_COUNT=0
set CAND_LIST=

rem NB: the failure paths below use `goto`, not `exit /b` inside the if-blocks. `exit /b N` nested in
rem a parenthesised block that also contains a FOR loop prints its message but leaves ERRORLEVEL 0,
rem so the build "fails" while every caller sees success -- verified here before this was rewritten.
if defined FORGE_HOME (
  call :findjar "%FORGE_HOME%"
  if not defined FORGE_JAR goto :nohome
) else (
  for /d %%D in ("%~dp0..\Forge*") do call :consider "%%~fD"
  for /d %%D in ("%USERPROFILE%\Documents\Forge*") do call :consider "%%~fD"
  if !CAND_COUNT! EQU 0 goto :nojar
  if !CAND_COUNT! GTR 1 goto :ambiguous
  call :findjar "!CAND_LIST!"
)
goto :build

:nohome
echo ERROR: FORGE_HOME is set to "%FORGE_HOME%"
echo        but no forge-gui-desktop *-jar-with-dependencies.jar is there.
exit /b 1

:nojar
echo ERROR: could not find a forge-gui-desktop *-jar-with-dependencies.jar.
echo        Set FORGE_HOME to a Forge install directory.
exit /b 1

:ambiguous
echo ERROR: found %CAND_COUNT% Forge installs and will not guess which to build against:
for %%C in (%CAND_LIST%) do echo          %%~C
echo        Set FORGE_HOME to the one you want ^(the bridge targets Forge-2.0.14^).
exit /b 1

:build

echo Building against %FORGE_JAR%
rem AZ_BUILD_OUT: compile into another class directory (e.g. out_dev) while a run's JVM executes from out;
rem rebuilding out under a live JVM is the one thing never to do. Unset = out, as always.
if defined AZ_BUILD_OUT (set OUT=%AZ_BUILD_OUT%) else (set OUT=%~dp0out)
set LIB=%~dp0lib
if not exist "%OUT%" mkdir "%OUT%"
set SRCLIST=%OUT%\sources.txt
if exist "%SRCLIST%" del "%SRCLIST%"
rem *** THE azbridge SOURCES ARE DISCOVERED, NOT LISTED. ***
rem This used to be one javac line naming every file. Adding a .java and forgetting to add it here
rem produced a build that reported SUCCESS while silently leaving the new class uncompiled -- and
rem then a stale or absent class at runtime, which reads as a mysterious runtime failure rather
rem than a build error. patch-src stays explicit because that set is a deliberate choice about
rem which Forge classes to override; src\forge\azbridge is ours and grows every session.
for %%F in ("%~dp0patch-src\forge\game\phase\PhaseHandler.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\limited\LimitedPlayerAI.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\mulligan\AbstractMulligan.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\ComputerUtilMana.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\ComputerUtil.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\AiCache.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\ComputerUtilCombat.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\ComputerUtilCard.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\AiController.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\AiProfileUtil.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\combat\CombatUtil.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\combat\Combat.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\combat\AttackConstraints.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\combat\AttackRequirement.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\replacement\ReplacementHandler.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\GameAction.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\ability\AbilityUtils.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\GameActionUtil.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\Match.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\trigger\TriggerHandler.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\trigger\Trigger.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\spellability\SpellAbility.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbility.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityContinuous.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\StaticEffect.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\StaticEffects.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\replacement\ReplacementEffect.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\spellability\SpellAbilityStackInstance.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\Game.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\util\collect\FCollection.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\util\Visitor.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\GameEntity.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\ActivationTable.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardChangedWords.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\token\TokenDb.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\trigger\TriggerChangesZone.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardView.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardCopyService.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\mana\Mana.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\mana\ManaPool.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\zone\MagicStack.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\cost\CostPartWithList.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\cost\CostPutCounter.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardDamageHistory.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\card\CardZoneTable.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\ability\effects\DestroyAllEffect.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\ability\effects\DestroyEffect.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\ability\effects\SacrificeAllEffect.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\ability\effects\SacrificeEffect.java") do call :addsrc "%%~fF"

for %%F in ("%~dp0patch-src\forge\game\ability\effects\ChangeZoneEffect.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\ability\effects\StoreSVarEffect.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\ability\effects\RepeatEffect.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\util\FileSection.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\GameSnapshot.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardState.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\Card.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAlternativeCost.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCastWithFlash.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityUnspentMana.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityDevotion.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityTurnPhaseReversed.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\trackable\Tracker.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\keyword\KeywordInstance.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\zone\PlayerZoneBattlefield.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\CardTraitBase.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\cost\CostAdjustment.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAssignNoCombatDamage.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantCrew.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantPreventDamage.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCountersRemain.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityDisableTriggers.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityPanharmonicon.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityActivateAbilityAsIfHaste.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAdapt.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAdditionalActivations.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAssignCombatDamageAsUnblocked.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityAttackRestrict.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityBlockRestrict.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantAttach.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantAttackBlock.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantBeCast.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantBeCopied.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantBeSuspected.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantBecomeMonarch.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantChangeDayTime.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantDiscard.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantDraw.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantExile.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantGainLosePayLife.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantPhase.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantPutCounter.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantRegenerate.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantSacrifice.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantTarget.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantTransform.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCantVenture.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityColorlessDamageSource.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityCombatDamageToughness.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityGainLifeRadiation.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityIgnoreHexproofShroud.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityIgnoreLandwalk.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityIgnoreLegendRule.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityInfectDamage.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityManaConvert.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityMaxCounter.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityMustAttack.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityMustBlock.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityMustTarget.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityNoCleanupDamage.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityNumLoyaltyAct.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityPlotZone.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilitySurveilNum.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityTapPowerValue.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityUntapOtherPlayer.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\staticability\StaticAbilityWitherDamage.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\spellability\TargetRestrictions.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\util\MyRandom.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\simulation\GameCopier.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\ai\LobbyPlayerAi.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\match\HostedMatch.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\limited\LimitedPoolType.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\limited\BoosterDraft.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\deck\DeckType.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\itemmanager\ColumnDef.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\match\input\InputPassPriority.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\gamemodes\match\input\InputConfirmMulligan.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\localinstance\properties\ForgeProfileProperties.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\zone\Zone.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\zone\PlayerZone.java") do call :addsrc "%%~fF"
for %%F in ("%~dp0patch-src\forge\game\card\CardProperty.java") do call :addsrc "%%~fF"
rem `for %%F in ("dir\*.java")` does NOT glob: quoting an item in a plain FOR
rem suppresses wildcard expansion, so that form contributed ZERO sources and the build
rem failed with "package forge.azbridge does not exist". /r quotes the DIRECTORY and leaves
rem the pattern bare, which globs and still tolerates the space in "Magic AI".
for /r "%~dp0src\forge\azbridge" %%F in (*.java) do call :addsrc "%%~fF"

rem *** A patch-src FILE THAT IS NOT LISTED ABOVE IS SILENTLY INERT. ***
rem It is not compiled, the build still reports SUCCESS, and the STOCK class runs -- so a fix
rem reads as applied, the rebuild looks clean, and the crash stack still names the stock line
rem number. That is the failure this file already warns about for src\, and patch-src was left
rem exposed to it: it cost a full audit round on the TargetRestrictions NPE fix.
for /r "%~dp0patch-src" %%F in (*.java) do (
  findstr /c:"%%~nxF" "%SRCLIST%" >nul || (
    echo BUILD FAILED: patch-src file %%~nxF is not listed in build.cmd, so it is compiled
    echo   NOT AT ALL while the build reports success and the stock class keeps running.
    echo   Add a line for it beside the other patch-src entries.
    rem `exit` and NOT `exit /b`: /b sets ERRORLEVEL inside the batch context, which does
    rem not reach a caller that launched this through cmd.exe -- `./build.cmd` from bash
    rem returned 0 with the guard firing. A build guard that cannot fail the build is not
    rem a guard, and this is the same reason a missing javac exits 0 here.
    exit 1
  )
)

rem --source/--target rather than --release: --release checks against the documented API of the
rem platform, and jdk.incubator.vector is not in it, so --release 17 fails with "module not found"
rem on the SIMD kernels. The JDK here IS 17, so the two are equivalent apart from that check.
rem -encoding UTF-8 is REQUIRED, not cosmetic: javac defaults to the platform charset
rem (windows-1252 here) and Forge sources carry UTF-8 curly quotes. Without it, copying an upstream
rem file into patch-src fails with "unmappable character (0x9D)" -- which reads as a corrupt file
rem rather than a compiler default. Hit on GameAction.java.
rem JDK 25 by explicit path, not PATH: a javac found on PATH was JDK 17 and would compile the wrong API.
rem --release 25 works here (vector is an incubator module but javac accepts it with --add-modules).
"C:\Users\nadav\Documents\jdk-25\bin\javac.exe" --release 25 --add-modules jdk.incubator.vector -encoding UTF-8 -cp "%FORGE_JAR%;%LIB%\*" -d "%OUT%" "@%SRCLIST%"
if errorlevel 1 exit /b 1
rem Stamp which jar these classes were compiled against, so the out/ tree records its own build
rem input: build/run skew is otherwise invisible.
> "%OUT%\BUILD_FORGE_JAR.txt" echo %FORGE_JAR%
echo Built forge-bridge classes in %OUT%
exit /b 0

:addsrc
rem Append one source path to the javac argfile, with FORWARD slashes.
rem javac applies Java string-escape processing to backslashes inside an argfile, so a
rem literal C:\Users\nadav\... is read as C:Users<newline>adav... --
rem it consumed the backslash-n as an escape. Quoted because this repo lives under "Magic AI".
set "P=%~1"
>> "%SRCLIST%" echo "%P:\=/%"
exit /b 0

:consider
rem Add %~1 to the candidate list if it holds a Forge jar and is not already listed.
if not exist "%~1" exit /b 0
set FOUND=
for %%F in ("%~1\forge-gui-desktop-*-jar-with-dependencies.jar") do set FOUND=%%~fF
if not defined FOUND exit /b 0
rem Substring test in pure batch. `find` is deliberately NOT used: on a PATH with Git Bash ahead of
rem System32 it resolves to the POSIX find, which does not take /i and fails the check silently.
if defined CAND_LIST if not "!CAND_LIST:%~1=!"=="!CAND_LIST!" exit /b 0
set /a CAND_COUNT+=1
if defined CAND_LIST (set CAND_LIST=!CAND_LIST! "%~1") else (set CAND_LIST="%~1")
exit /b 0

:findjar
if not exist "%~1" exit /b 0
for %%F in ("%~1\forge-gui-desktop-*-jar-with-dependencies.jar") do set FORGE_JAR=%%~fF
exit /b 0
