"""Compare both classifiers and the manual review policy on dev.tsv."""

from router import TRAIN, Router, read_data


def evaluate(model, rows):
    labeled = [(model.predict(text), label, text) for label, text in rows]
    topics = [(p, label) for p, label, _ in labeled if label != "review"]
    unknown = [p for p, label, _ in labeled if label == "review"]
    print(f"nearest   {sum(p.nearest == y for p, y in topics)}/{len(topics)}")
    print(f"network   {sum(p.label == y for p, y in topics)}/{len(topics)}")

    print("\nthreshold   routed   correct/routed   off-topic sent to review")
    for threshold in (0.5, 0.7, 0.9):
        routed = [(p, y) for p, y in topics if p.route(threshold) != "review"]
        correct = sum(p.label == y for p, y in routed)
        rejected = sum(p.route(threshold) == "review" for p in unknown)
        print(
            f"{threshold:9.1f}   {len(routed):2}/{len(topics)}    "
            f"{correct:2}/{len(routed):<12}   {rejected}/{len(unknown)}"
        )

    print("\nNetwork mistakes before review:")
    for p, label, text in labeled:
        if label != "review" and label != p.label:
            print(f"{label:9} -> {p.label:9}  {text}")


if __name__ == "__main__":
    evaluate(Router(read_data(TRAIN)), read_data(TRAIN.with_name("dev.tsv")))
