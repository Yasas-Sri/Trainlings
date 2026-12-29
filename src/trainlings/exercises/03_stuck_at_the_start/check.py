from trainlings.data import many_classes


def evaluate(exercise, result, seed):
    model = result.eval()
    x, y = many_classes(4000, seed + 10_000)
    return (model(x).argmax(1) == y).float().mean()
