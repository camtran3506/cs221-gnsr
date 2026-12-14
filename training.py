import json
import random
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

        self.tokenizer.add_special_tokens({'additional_special_tokens': ['[H]', '[T]', '[HEAD]', '[/HEAD]', '[TAIL]', '[/TAIL]']})
        self.model.encoder.resize_token_embeddings(len(self.tokenizer))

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
            else:
                epoch_results.append(self.evaluate(epoch, 'test'))
            if use_cuda:
                torch.cuda.empty_cache()

        return epoch_results

    def train(self, epoch_callback=None):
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
        is_target_eval = eval_args is not None
        macro_by_gold = is_target_eval
        cache_key = (args.dataset, args.num_unseen_labels, args.seed, eval_type, is_target_eval)
        if cache_key not in self._eval_loaders:
            self._eval_loaders[cache_key] = load_dataset(
                args, self.tokenizer, load_type=eval_type, deterministic_eval=is_target_eval
            )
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