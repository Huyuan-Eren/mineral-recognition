from training.train_seg import build_parser


def test_default_loss_and_ema_are_off():
    args = build_parser().parse_args(
        [
            "--train-manifest",
            "train.csv",
            "--val-manifest",
            "val.csv",
            "--num-classes",
            "23",
        ]
    )

    assert args.loss == "ce_dice"
    assert args.ema_decay == 0.0
    assert args.class_balance is False
    assert args.focal_gamma == 2.0


def test_class_balance_and_focal_loss_are_selectable():
    args = build_parser().parse_args(
        [
            "--train-manifest",
            "train.csv",
            "--val-manifest",
            "val.csv",
            "--num-classes",
            "23",
            "--loss",
            "focal_dice",
            "--ema-decay",
            "0.999",
            "--class-balance",
        ]
    )

    assert args.loss == "focal_dice"
    assert args.ema_decay == 0.999
    assert args.class_balance is True
