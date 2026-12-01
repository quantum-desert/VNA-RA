from __future__ import annotations

from pathlib import Path

import pytest

from vna_ra import __version__, config
from vna_ra.__main__ import parse_args


def test_defaults():
    args = parse_args([])
    assert args.simulate is False
    assert args.resource is None  # -> last used, else config.DEFAULT_RESOURCE
    assert args.data_dir is None  # -> last used, else config.DEFAULT_DATA_DIR
    assert args.no_warning is False


def test_options():
    args = parse_args(["--simulate", "--resource", "TCPIP::1.2.3.4::INSTR",
                       "--data-dir", "D:/data", "--no-warning", "-v"])
    assert args.simulate and args.no_warning and args.verbose
    assert args.resource == "TCPIP::1.2.3.4::INSTR"
    assert args.data_dir == Path("D:/data")


def test_version(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--version"])
    assert __version__ in capsys.readouterr().out


def test_default_data_dir_is_next_to_project():
    # The MATLAB app wrote to ../VNA_data relative to the app folder.
    assert config.DEFAULT_DATA_DIR == config.PROJECT_ROOT.parent / "VNA_data"
