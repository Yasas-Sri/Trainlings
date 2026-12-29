from trainlings.data import arrows


def evaluate(exercise, result, seed):
    model = result.eval()
    x, y = arrows(1500, seed + 10_000)
    return (model(x).argmax(1) == y).float().mean()
