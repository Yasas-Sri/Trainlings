from trainlings.data import patients


def evaluate(exercise, result, seed):
    model, promised = result
    x, y, _ = patients(3000, 1, seed + 10_000)
    real = (model.eval()(x).argmax(1) == y).float().mean().item()
    return abs(promised - real)
