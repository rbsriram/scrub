from scrub.cli import main


def test_learn_distinctive_saves_and_exits_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    code = main(["--learn", "Member ID", "--examples", "MB-1001,MB-2002"])
    assert code == 0
    out = capsys.readouterr().out
    assert "learned 'Member ID'" in out
    assert "shape alone" in out
    assert (tmp_path / "r.json").exists()


def test_learn_loose_without_context_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    code = main(["--learn", "Loose Card", "--examples", "12345678,87654321"])
    assert code == 1
    assert "loose format" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_learn_loose_with_context_saves(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    code = main(
        [
            "--learn",
            "Labour Card",
            "--examples",
            "12345678,87654321",
            "--context",
            "labour card,card no",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "fires only next to a label" in out
    assert (tmp_path / "r.json").exists()


def test_learn_without_examples_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SCRUB_RECOGNIZERS_PATH", str(tmp_path / "r.json"))
    monkeypatch.setattr("builtins.input", lambda _: "")  # finish immediately
    assert main(["--learn", "Empty"]) == 1
    assert "no examples" in capsys.readouterr().err


def test_list_recognizers_shows_builtins(capsys):
    assert main(["--list-recognizers"]) == 0
    out = capsys.readouterr().out
    assert "emirates_id" in out
    assert "aadhaar" in out


def test_no_path_errors(capsys):
    assert main([]) == 1
    assert "required" in capsys.readouterr().err
