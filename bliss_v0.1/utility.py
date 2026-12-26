import torch
import os
import copy

class EarlyStopping():
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_parameters = None
        self.best_epoch = 0

    def __call__(self, val_loss, model, epoch):

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_parameters = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch + 1
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best_parameters(self, model):
        if self.best_parameters is not None:
            model.load_state_dict(self.best_parameters)
            print("Restored from epoch:", self.best_epoch)

class Checkpoint:
    def __init__(self, filepath, mode="low"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.filepath = filepath
        self.mode = mode

        if self.mode == "low":
            self.best_loss = float('+inf')
        elif self.mode == "high":
            self.best_loss = float('-inf')
        else:
            raise ValueError("mode must be 'low' or 'high' ")

        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def __call__(self, model, loss, optimizer, epoch, scheduler=None):
        improved = False
        loss = float(loss)
        
        if self.mode == "low" and loss < self.best_loss:
            self.best_loss = loss
            improved = True
        elif self.mode == "high" and loss > self.best_loss:
            self.best_loss = loss
            improved = True

        if improved:
            state = {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), 
                "loss": self.best_loss,
            }
            if scheduler is not None:
                state["scheduler_state"] = scheduler.state_dict()

            torch.save(state, self.filepath)

    def restore(self, model, optimizer=None, scheduler=None):
        checkpoint = torch.load(self.filepath, map_location=self.device, weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        if optimizer is not None and "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])

        return checkpoint
