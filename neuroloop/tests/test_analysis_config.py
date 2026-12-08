"""Real analyses use Section 7's resampling counts unless a smaller number is passed explicitly."""

from argparse import Namespace

from neuroloop.utils import analysis_defaults


def test_unset_counts_come_from_the_analysis_config():
    args = Namespace(n_boot=None, n_perm=None)
    analysis_defaults(args)
    assert (args.n_boot, args.n_perm) == (2000, 1000)


def test_explicit_counts_are_kept():
    args = Namespace(n_boot=50)  # a script without --n-perm
    analysis_defaults(args)
    assert args.n_boot == 50 and not hasattr(args, "n_perm")
