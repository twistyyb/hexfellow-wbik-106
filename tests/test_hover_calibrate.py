import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import make_wipe_area  # noqa: E402
from hover_calibrate import calibrate  # noqa: E402


def test_nose_up_pad_pitches_further_down_and_middle_error_moves_the_offset():
    pitch, offset, tilt, middle = calibrate(.034, .041, .03, 45., .129, .115)
    assert tilt == pytest.approx(3.48, abs=.01) and pitch == pytest.approx(45 + tilt)
    assert middle == pytest.approx(.0375) and offset == pytest.approx(.129 - .0075)


def test_level_pad_at_the_planned_hover_changes_nothing():
    pitch, offset, tilt, middle = calibrate(.03, .03, .03, 48., .129, .115)
    assert (pitch, offset, tilt) == (48., .129, 0.)


def test_deeper_drop_and_the_hover_stop_change_the_plan():
    normal = make_wipe_area.build(drop_m=.104)
    deeper = make_wipe_area.build(drop_m=.12)
    assert deeper['hands']['right'][1]['by'][2] == pytest.approx(normal['hands']['right'][1]['by'][2] - .016)
    hover = make_wipe_area.build(liftoff_m=.03, hover_hold_s=60.)
    labels = [s[0] for s in hover['stages']]
    assert any(l.startswith('Hover 3.0 cm') for l in labels) and not any(l.startswith('Wipe') for l in labels)
    assert normal['stages'][1][0] == hover['stages'][1][0]
    assert hover['hands']['right'][4]['by'][2] == pytest.approx(normal['hands']['right'][4]['by'][2] + .03)


def test_pitch_outside_the_wrist_range_is_refused():
    with pytest.raises(ValueError):
        make_wipe_area.build(pitch_deg=54.)
