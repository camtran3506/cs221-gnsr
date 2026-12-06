import json
import os
import random
import re
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from modeling import RelationClassifier
from utils import load_dataset, compute_macro_PRF
from transformers.trainer import get_parameter_names, ALL_LAYERNORM_LAYERS

class Trainer:
    def __init__(self, args):
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.encoder_name)
        self.model = RelationClassifier(args).to(args.device)
        self._eval_loaders = {}
        self.checkpoint_path = None
        self.best_dev_metrics = None
        self.dev_epoch_metrics = None

        self.tokenizer.add_special_tokens({'additional_special_tokens': ['[H]', '[T]', '[HEAD]', '[/HEAD]', '[TAIL]', '[/TAIL]']})
        self.model.encoder.resize_token_embeddings(len(self.tokenizer))

    def _resolve_in_domain_checkpoint_path(self):
        model_tag = re.sub(r'[^A-Za-z0-9._-]+', '_', self.args.encoder_name).strip('._')[-80:] or 'model'
        ablation = getattr(self.args, 'ablation', 'none')
        return Path('./checkpoints/in_domain_dev') / model_tag / ablation / self.args.dataset / self.args.num_unseen_labels / f'seed_{self.args.seed}.pt'

    def evaluate_preserving_rng(self, epoch, eval_type, eval_args=None):
        """Validation/evaluation must not change subsequent training randomness."""
        python_state, numpy_state = random.getstate(), np.random.get_state()
        use_cuda = torch.cuda.is_available() and 'cuda' in str(self.args.device)
        devices = [torch.device(self.args.device)] if use_cuda else []
        try:
            with torch.random.fork_rng(devices=devices):
                return self.evaluate(epoch, eval_type, eval_args=eval_args)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def training(self, data_loader, optimizer, num_epochs, epoch_callback=None):
        num_steps = num_epochs * len(data_loader)
        num_warmup_steps = int(num_steps * self.args.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_steps)
        use_cuda = torch.cuda.is_available() and 'cuda' in str(self.args.device)
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

        epoch_results = []
        use_dev_selection = (epoch_callback is None) and getattr(self.args, 'select_by_dev', False)
        best_state = None
        if use_dev_selection:
            self.best_dev_metrics = None

        for epoch in range(num_epochs):
            self.model.train()

            pbar = tqdm(range(len(data_loader)))
            for i, x in zip(pbar, data_loader):
                optimizer.zero_grad()

                for k, v in x.items():
                    if isinstance(v, torch.Tensor):
                        x[k] = v.to(self.args.device)

                with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_cuda):
                    loss = self.model(**x).loss

                if torch.isnan(loss).any():
                    print('Warning: NaN loss detected!')
                    continue

                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                scaler.step(optimizer)
                old_scaler = scaler.get_scale()
                scaler.update()
                new_scaler = scaler.get_scale()
                if new_scaler >= old_scaler:
                    scheduler.step()
                del x
                if use_cuda:
                    torch.cuda.empty_cache()
                description = f"epoch: {epoch} | step: {i} | loss: {loss.item():.4f}"
                pbar.set_description(description)

            if use_cuda:
                torch.cuda.empty_cache()
            if epoch_callback is not None:
                epoch_results.append(epoch_callback(epoch))
            elif use_dev_selection:
                result = self.evaluate_preserving_rng(epoch, 'dev')
                metrics = {name: result[name] for name in ('epoch', 'precision', 'recall', 'f1')}
                epoch_results.append(metrics)
                if self.best_dev_metrics is None or metrics['f1'] > self.best_dev_metrics['f1']:
                    self.best_dev_metrics = metrics
                    best_state = {name: value.detach().cpu().clone()
                                  for name, value in self.model.state_dict().items()}
            else:
                epoch_results.append(self.evaluate(epoch, 'test'))
            if use_cuda:
                torch.cuda.empty_cache()

        if use_dev_selection:
            self.dev_epoch_metrics = epoch_results
            best_epoch = self.best_dev_metrics['epoch']
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.checkpoint_path.with_suffix('.pt.tmp')
            torch.save({'model': best_state, 'epoch': best_epoch, 'seed': self.args.seed,
                        'args': dict(vars(self.args)), 'num_epochs_trained': num_epochs,
                        'dev_metrics': self.best_dev_metrics, 'dev_epoch_metrics': epoch_results}, temporary)
            os.replace(temporary, self.checkpoint_path)
            self.model.load_state_dict(best_state)
            del best_state
            print(f'Selected epoch {best_epoch + 1} by dev F1={self.best_dev_metrics["f1"]:.6f}; '
                  f'checkpoint: {self.checkpoint_path}')
            return [self.evaluate(best_epoch, 'test')]

        return epoch_results

    def train(self, epoch_callback=None):
        if epoch_callback is None and getattr(self.args, 'select_by_dev', False):
            self.checkpoint_path = self._resolve_in_domain_checkpoint_path()
            if getattr(self.args, 'resume', False) and self.checkpoint_path.is_file():
                saved = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
                for name in ('encoder_name', 'hidden_size', 'ablation', 'max_length', 'dataset', 'num_unseen_labels'):
                    if saved['args'][name] != getattr(self.args, name):
                        raise ValueError(f'Checkpoint {name} differs: {self.checkpoint_path}')
                if saved['num_epochs_trained'] != self.args.num_epochs:
                    raise ValueError(f'Checkpoint epoch count differs ({saved["num_epochs_trained"]} vs {self.args.num_epochs}); '
                                     f'remove {self.checkpoint_path} to retrain.')
                self.model.load_state_dict(saved.pop('model'))
                self.best_dev_metrics = saved['dev_metrics']
                self.dev_epoch_metrics = saved['dev_epoch_metrics']
                return [self.evaluate(saved['epoch'], 'test')]
            if self.checkpoint_path.exists():
                raise FileExistsError(f'{self.checkpoint_path} already exists; pass --resume to reuse it '
                                      'or remove it to retrain from scratch.')

        train_loader = load_dataset(self.args, self.tokenizer, load_type='train')

        decay_parameters = get_parameter_names(self.model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if 'bias' not in name]
        encoder_parameters = [name for name, _ in self.model.named_parameters() if 'encoder' in name]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if (n in decay_parameters and n not in encoder_parameters and p.requires_grad)],
                "weight_decay": self.args.weight_decay,
                "lr": self.args.others_lr
            },
            {
                "params": [p for n, p in self.model.named_parameters() if (n not in decay_parameters and n not in encoder_parameters and p.requires_grad)],
                "weight_decay": 0.0,
                "lr": self.args.others_lr
            },
            {
                "params": [p for n, p in self.model.named_parameters() if (n in decay_parameters and n in encoder_parameters and p.requires_grad)],
                "weight_decay": self.args.weight_decay,
                "lr": self.args.encoder_lr
            },
            {
                "params": [p for n, p in self.model.named_parameters() if (n not in decay_parameters and n in encoder_parameters and p.requires_grad)],
                "weight_decay": 0.0,
                "lr": self.args.encoder_lr
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters)

        return self.training(train_loader, optimizer, self.args.num_epochs, epoch_callback=epoch_callback)

    def evaluate(self, epoch, eval_type, eval_args=None):
        args = self.args if eval_args is None else eval_args
        macro_by_gold = getattr(args, 'cross_domain', False) or getattr(args, 'select_by_dev', False)
        cache_key = (args.dataset, args.num_unseen_labels, args.seed, eval_type,
                     getattr(args, 'cross_domain', False), getattr(args, 'select_by_dev', False))
        if cache_key not in self._eval_loaders:
            self._eval_loaders[cache_key] = load_dataset(args, self.tokenizer, load_type=eval_type)
        eval_loader = self._eval_loaders[cache_key]

        self.model.eval()

        all_preds = []
        all_golds = []
        all_sample_indices = []

        pbar = tqdm(range(len(eval_loader)))
        for i, x in zip(pbar, eval_loader):
            for k, v in x.items():
                if isinstance(v, torch.Tensor):
                    x[k] = v.to(self.args.device)

            with torch.no_grad():
                logits = self.model(**x).logits.view(len(x['golden_labels']), -1)

            preds = torch.argmax(logits, dim=-1).tolist()

            all_preds.extend(preds)
            all_golds.extend(x['golden_labels'])
            all_sample_indices.extend(x['sample_indices'])

        all_preds = np.array(all_preds)
        all_golds = np.array(all_golds)

        precision, recall, f1 = compute_macro_PRF(all_preds, all_golds, macro_by_gold=macro_by_gold)

        if macro_by_gold:
            print(f'dataset: {args.dataset} | split: {eval_type} | '
                  f'm: {len(eval_loader.collate_fn.relations)} | samples: {len(eval_loader.dataset)}')
        print('seed: ', args.seed)
        print('epoch: ', epoch)
        print('precision: ', precision)
        print('recall: ', recall)
        print('f1: ', f1)

        relations = eval_loader.collate_fn.relations
        raw_data = eval_loader.dataset.data
        return {
            'seed': args.seed,
            'epoch': epoch,
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'preds_by_idx': {int(idx): relations[int(p)] for idx, p in zip(all_sample_indices, all_preds)},
            'golds_by_idx': {int(idx): relations[int(g)] for idx, g in zip(all_sample_indices, all_golds)},
            'relations': list(relations),
            'raw_data': raw_data,
        }