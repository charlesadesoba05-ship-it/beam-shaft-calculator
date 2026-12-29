import math

import pytest

from beamcalc import hollow_circle, i_beam, parse_section, rectangle, solid_circle
from beamcalc.cli import main


def test_rectangle():
    s = rectangle(50, 100)
    assert s.I == pytest.approx(50 * 100**3 / 12)
    assert s.Z == pytest.approx(50 * 100**2 / 6)


def test_circles():
    assert solid_circle(40).I == pytest.approx(math.pi * 40**4 / 64)
    assert solid_circle(40).J == pytest.approx(math.pi * 40**4 / 32)
    assert hollow_circle(60, 50).I == pytest.approx(math.pi * (60**4 - 50**4) / 64)


def test_i_beam_matches_parallel_axis_sum():
    b, h, tf, tw = 100, 200, 10, 6
    flange = b * tf**3 / 12 + b * tf * ((h - tf) / 2) ** 2
    web = tw * (h - 2 * tf) ** 3 / 12
    assert i_beam(b, h, tf, tw).I == pytest.approx(2 * flange + web)


def test_parse_section_errors():
    assert parse_section("rect:50,100").I == rectangle(50, 100).I
    for bad in ["hex:10", "rect:50", "circle:abc", "tube:50,60"]:
        with pytest.raises(ValueError):
            parse_section(bad)


def test_cli_beam(capsys, tmp_path):
    out = tmp_path / "beam.png"
    code = main(["beam", "--length", "2000", "--section", "rect:50,100", "--point", "1000@1000", "--plot", str(out)])
    assert code == 0
    assert "Max bending moment" in capsys.readouterr().out
    assert out.exists()


def test_cli_shaft_sizing(capsys):
    code = main(["shaft", "--sut", "724", "--sy", "565", "--Ma", "142.4", "--Tm", "124.3",
                 "--kt", "1.68", "--q", "0.85", "--kts", "1.42", "--qs", "0.92", "--target-n", "2"])
    assert code == 0
    assert "Smallest diameter" in capsys.readouterr().out


def test_cli_reports_bad_input(capsys):
    assert main(["beam", "--length", "1000", "--section", "rect:50,100", "--point", "10@2000"]) == 2
    assert "error" in capsys.readouterr().err
