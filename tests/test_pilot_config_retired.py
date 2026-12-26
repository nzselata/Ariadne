"""The pilot guard drops a retired switch's fragment only in the state the code now always runs; the other state fails."""
from tools.pilot_config import compare

OLD_VIEW = "estimate redeal=false meandraw=true meanlib=true | library zones 2 (handzone=false) | oppnet=OFF"
NEW_VIEW = "estimate redeal=false | library zones 2 (handzone=false) | oppnet=OFF"
OLD_ROLL = ("ON, max 64 per declaration, pruning ON, watcher gate per event, approximate bounds up/down lord "
            "+0.010/-0.020")
NEW_ROLL = "max 64 per declaration, approximate bounds up/down lord +0.010/-0.020"


def test_recorded_in_the_now_always_state_matches_the_shorter_line():
    assert compare({"opp_view": OLD_VIEW, "combat_roll": OLD_ROLL}, {"opp_view": NEW_VIEW, "combat_roll": NEW_ROLL}) == []
    # the old build's own line still matches itself
    assert compare({"opp_view": OLD_VIEW}, {"opp_view": OLD_VIEW}) == []


def test_recorded_in_the_retired_other_state_fails():
    assert compare({"opp_view": OLD_VIEW.replace("meandraw=true", "meandraw=false")}, {"opp_view": NEW_VIEW})
    assert compare({"combat_roll": "OFF"}, {"combat_roll": NEW_ROLL})
    assert compare({"combat_roll": OLD_ROLL.replace("pruning ON", "pruning OFF")}, {"combat_roll": NEW_ROLL})


def test_a_live_switch_is_never_dropped():
    assert compare({"opp_view": OLD_VIEW.replace("redeal=false", "redeal=true")}, {"opp_view": NEW_VIEW})
