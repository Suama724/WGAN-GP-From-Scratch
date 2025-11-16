def get_config():
    return {
        "dim": 128,
        "batch_size": 50,
        "critic_iters": 5,
        "lambda": 10,
        "iters": 200000,
        "output_dim": 784,
        "noise_dim": 128,
        "learning_rate": 1e-4,
        "beta_1": 0.5,
        "beta_2": 0.9,
    }
