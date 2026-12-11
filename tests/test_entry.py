import pytest

from adamixture.entry import parse_args


MIN_ARGS = ["--save_dir", "out", "--data_path", "data.bed", "--name", "t"]


def test_k1_is_accepted() -> None:
    args = parse_args(["-k", "1", *MIN_ARGS])
    assert args.k == 1


def test_min_k1_is_accepted() -> None:
    args = parse_args(["--min_k", "1", "--max_k", "6", *MIN_ARGS])
    assert args.min_k == 1
    assert args.max_k == 6


def test_k0_is_rejected() -> None:
    with pytest.raises(SystemExit):
        parse_args(["-k", "0", *MIN_ARGS])


def test_beta_als_invalid_rejected() -> None:
    with pytest.raises(SystemExit):
        parse_args(["-k", "2", "--beta_als", "-0.1", *MIN_ARGS])
    with pytest.raises(SystemExit):
        parse_args(["-k", "2", "--beta_als", "1.0", *MIN_ARGS])


def test_n_inits_and_als_starts_defaults() -> None:
    args = parse_args(["-k", "2", *MIN_ARGS])
    assert args.n_inits == 1
    assert args.als_starts == 3


def test_n_inits_and_als_starts_invalid_rejected() -> None:
    with pytest.raises(SystemExit):
        parse_args(["-k", "2", "--n_inits", "0", *MIN_ARGS])
    with pytest.raises(SystemExit):
        parse_args(["-k", "2", "--als_starts", "0", *MIN_ARGS])


def test_plot_is_opt_in_by_default() -> None:
    args = parse_args(["-k", "2", *MIN_ARGS])
    assert args.plot is None and args.plot_single is None

    args_range = parse_args(["--min_k", "2", "--max_k", "4", *MIN_ARGS])
    assert args_range.plot is None and args_range.plot_single is None

    args_plot = parse_args(["-k", "2", "--plot", *MIN_ARGS])
    assert args_plot.plot == [] and args_plot.plot_format == "png" and args_plot.plot_dpi == 300

    args_pdf = parse_args(["-k", "2", "--plot", "pdf", "150", *MIN_ARGS])
    assert args_pdf.plot_format == "pdf" and args_pdf.plot_dpi == 150
