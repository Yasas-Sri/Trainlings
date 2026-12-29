from trainlings.data import house_prices


def evaluate(exercise, result, seed):
    model = result.eval()
    x, y = house_prices(2000, seed + 10_000)
    pred = model(x).flatten()
    return 1 - ((pred - y) ** 2).mean() / y.var()
