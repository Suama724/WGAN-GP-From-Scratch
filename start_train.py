from trainer import Trainer

from config import get_config

if __name__ == "__main__":
    config = get_config()
    trainer = Trainer(config)
    trainer.run()