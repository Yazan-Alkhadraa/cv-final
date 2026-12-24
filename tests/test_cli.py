from src.__main__ import make_parser, parse_size


def test_parse_size():
    assert parse_size("640x480") == (640, 480)


def test_cli_exposes_camera_and_latest_frame_options():
    args = make_parser().parse_args(["--words", "words.txt", "--source", "0", "--backend", "dshow", "--threaded"])
    assert args.source == "0"
    assert args.size == (640, 480)
    assert args.backend == "dshow"
    assert args.threaded is True
