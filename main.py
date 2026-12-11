"""Commandes reproductibles du projet HandVision AI."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    extract = actions.add_parser("extract", help="Extraire les landmarks avec reprise SQLite.")
    extract.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    train = actions.add_parser("train", help="Entraîner et calibrer un classifieur.")
    train.add_argument("model", choices=("svm", "random_forest"))
    actions.add_parser("evaluate", help="Sélectionner sur validation et évaluer sur test.")
    options = parser.parse_args()

    if options.action == "extract":
        from src.extraction import extract
        print(extract(options.workers).to_string(index=False))
    else:
        import json
        from src.training import evaluate, train

        if options.action == "train":
            print(json.dumps(train(options.model), indent=2, ensure_ascii=False))
        else:
            print(evaluate().to_string(index=False))


if __name__ == "__main__":
    main()
