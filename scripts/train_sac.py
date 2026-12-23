import tyro
from dcr.rl.sac import SACConfig, train

if __name__ == "__main__":
    train(tyro.cli(SACConfig))
