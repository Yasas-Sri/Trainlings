from trainlings.data import spirals


def evaluate(exercise, result, seed):
    model = result.eval()
    x, y = spirals(2000, seed + 10_000)
    return (model(x).argmax(1) == y).float().mean()
