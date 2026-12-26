import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from utility import EarlyStopping

class GPT_Trainer():

    def  __init__(self, model, patience=None, min_delta=1e-3, max_grad_norm=1.0, checkpoint=None, metrics=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        self.patience = patience
        self.min_delta = min_delta
        self.max_grad_norm = max_grad_norm
        self.checkpoint = checkpoint
        self.metrics = metrics.to(self.device) if metrics is not None else None

        self.train_history = []
        self.val_history = []

    def train(self, train_data, epochs, epoch_print, optimizer, scheduler=None, val_data=None, accum_steps=2, resume=False):

        self.train_history = []
        self.val_history = []

        if self.metrics is not None:
            self.metrics.reset()

        start_epoch = 0
        if resume and self.checkpoint is not None and os.path.exists(self.checkpoint.filepath):
            checkpoint = self.checkpoint.restore(self.model, optimizer, scheduler)
            start_epoch = checkpoint["epoch"]
            self.checkpoint.best_loss = checkpoint["loss"]
            print(f"Checkpoint Resumed at epoch {start_epoch} and Loss is {checkpoint['loss']}")

        if self.patience is not None:
            if val_data is None:
                raise ValueError("Validation data must be provided when using early stopping.")
            elif val_data is not None:
                early_stopping = EarlyStopping(patience=self.patience, min_delta=self.min_delta)

        for epoch in range(start_epoch, epochs):
            self.model.train()
            total_loss = 0.0
            total_tokens = 0

            progressbar = tqdm(train_data, desc=f"Epoch {epoch + 1}/{epoch}", leave=True)
            optimizer.zero_grad(set_to_none=True)
            
            for batch_index, (input_ids, target_ids) in enumerate(progressbar):

                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                valid_tokens = (target_ids != -1).sum().item()
                if valid_tokens == 0:
                    continue

                logits =  self.model(input_ids)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1),
                                       ignore_index=-1)

                if self.metrics is not None:
                    self.metrics.update(logits, target_ids)

                total_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens

                (loss / accum_steps).backward()

                should_step = (
                    (batch_index + 1) % accum_steps == 0 or
                    (batch_index + 1) == len(train_data))

                if should_step:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    if scheduler is not None:
                        scheduler.step()

            avg_train_loss = total_loss / max(total_tokens, 1)
            train_metrics = {}

            if self.metrics is not None:
                computed = self.metrics.compute()
                train_metrics = {k: v.item() for k, v in computed.items()}
                self.metrics.reset()

            self.train_history.append(avg_train_loss)

            # Validation
            if val_data is not None:

                model = self.model
                evaluator = GPT_Evaluator(model, metrics=self.metrics)
                val_loss, val_metrics = evaluator.evaluate(test_data=val_data)
                self.val_history.append(val_loss)

                if self.checkpoint is not None: 
                    self.checkpoint(model=self.model, loss=val_loss, optimizer=optimizer, epoch=epoch, scheduler=scheduler)

                if (epoch + 1) % epoch_print == 0:
                    print("Epoch", epoch + 1, "Loss:", avg_train_loss, "Validation Loss:", val_loss)
                    print("Train Metrics", train_metrics, "validation Metric", val_metrics)

                if self.patience is not None:
                    if early_stopping(val_loss, model, epoch):
                        print("Early stopping at epoch:", epoch + 1)
                        early_stopping.restore_best_parameters(model)
                        break

            else:
                if (epoch + 1) % epoch_print == 0:
                    print("Epoch", epoch + 1, "Loss:", avg_train_loss)
                    print("Train Metrics", train_metrics)

                if self.checkpoint is not None: 
                    self.checkpoint(model=self.model, loss=avg_train_loss, optimizer=optimizer, epoch=epoch, scheduler=scheduler)

        return self.train_history, self.val_history

class GPT_Evaluator():

    def __init__(self, model, metrics=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.metrics = metrics.to(self.device) if metrics is not None else None

    @torch.no_grad()
    def evaluate(self, test_data):
        self.model.eval()

        if self.metrics is not None:
            self.metrics.reset()

        total_tokens = 0
        total_loss = 0.0

        for input_ids, target_ids in test_data:
        
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)
            valid_tokens = (target_ids != -1).sum().item()
            if valid_tokens == 0:
                continue

            logits =  self.model(input_ids)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1),
                                   ignore_index=-1)

            if self.metrics is not None:
                self.metrics.update(logits, target_ids)

            total_tokens += valid_tokens
            total_loss += loss.item() * valid_tokens

        eval_loss = total_loss / max(total_tokens, 1)
        
        eval_metrics = {}
        if self.metrics is not None:
            computed = self.metrics.compute()
            eval_metrics = {k: v.item() for k, v in computed.items()}
            self.metrics.reset()

        return eval_loss, eval_metrics