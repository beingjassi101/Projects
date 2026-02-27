"""Training Logger with TensorBoard Support."""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional


class TrainingLogger:
    """Handles logging during model training."""

    def __init__(
        self,
        log_dir: str = "results/logs",
        experiment_name: Optional[str] = None,
        use_tensorboard: bool = True,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.experiment_name = experiment_name

        # File logger
        log_file = self.log_dir / f"{experiment_name}.log"
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(logging.INFO)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        self.logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter("%(message)s")
        )
        self.logger.addHandler(console_handler)

        # TensorBoard
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir = self.log_dir / "tensorboard" / experiment_name
                self.writer = SummaryWriter(log_dir=str(tb_dir))
            except ImportError:
                self.logger.warning("TensorBoard not available.")

    def log_epoch(self, epoch: int, metrics: Dict, prefix: str = "train"):
        msg = f"Epoch {epoch} [{prefix}] - "
        msg += " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()
                         if isinstance(v, (int, float)))
        self.logger.info(msg)

        if self.writer:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"{prefix}/{key}", value, epoch)

    def log_message(self, message: str):
        self.logger.info(message)

    def close(self):
        if self.writer:
            self.writer.close()
