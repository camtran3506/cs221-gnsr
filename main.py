import csv
import faulthandler
import gc
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from copy import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path

faulthandler.enable()


def _evict_torch_so_page_cache():
    """Evict cached RAM pages of torch shared libraries so fresh copies are read from disk."""
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        return
    for sp in sys.path:
        torch_lib = os.path.join(sp, 'torch', 'lib')
        if os.path.isdir(torch_lib):
            for so_path in glob.glob(os.path.join(torch_lib, '*.so*')):
                try:
                    fd = os.open(so_path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass


_evict_torch_so_page_cache()
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
import random
import numpy as np
from config import parsers
from training import Trainer
from transformers import set_seed
from utils import add_entity_markers
from preprocess_cross_domain import TEST_SETTINGS

CROSS_DOMAIN_PROTOCOL = 'fewrel_test_best_v1'
DATA_DIR = Path('./Datasets')
CROSS_DOMAIN_CHECKPOINT_ROOT = Path('./checkpoints/cross_domain')
SCORE_DIR = Path('./logs/scores')

os.environ['TOKENIZERS_PARALLELISM'] = '0'

seed = 42
set_seed(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = str(seed)


def _format_confused_pairs(pair_counter, pair_seeds=None):
    """Sort confused (gold, pred) relation pairs by frequency descending."""
    sorted_pairs = sorted(pair_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    results = []
    for (gold_rel, pred_rel), count in sorted_pairs:
        entry = {
            'gold_relation': gold_rel,
            'pred_relation': pred_rel,
            'count': count,
        }
        if pair_seeds is not None:
            entry['seeds'] = sorted(pair_seeds[(gold_rel, pred_rel)])
        results.append(entry)
    return results


def _mean_metrics(metric_dicts):
    """Compute arithmetic mean of precision, recall, and f1 across seeds."""
    if not metric_dicts:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    n = len(metric_dicts)
    return {
        key: sum(m[key] for m in metric_dicts) / n
        for key in ('precision', 'recall', 'f1')
    }


def build_seed_analysis(args, current_seed, epoch_results):
    """Collect per-seed summary metrics and samples misclassified in every epoch."""
    best_ep_res = max(epoch_results, key=lambda r: r['f1'])
    last_ep_res = epoch_results[-1]
    raw_data = best_ep_res['raw_data']

    rel_totals = Counter()
    rel_wrong_all = Counter()
    rel_wrong_best = Counter()
    confused_all_counter = Counter()
    confused_best_counter = Counter()
    error_samples = []
    wrong_best_count = 0

    for sample_idx, item in enumerate(raw_data):
        gold_rel = best_ep_res['golds_by_idx'][sample_idx]
        preds_by_epoch = {str(r['epoch']): r['preds_by_idx'][sample_idx] for r in epoch_results}
        pred_best = best_ep_res['preds_by_idx'][sample_idx]

        rel_totals[gold_rel] += 1
        wrong_all = all(r['preds_by_idx'][sample_idx] != gold_rel for r in epoch_results)
        wrong_best = pred_best != gold_rel

        if wrong_best:
            wrong_best_count += 1
            rel_wrong_best[gold_rel] += 1
            confused_best_counter[(gold_rel, pred_best)] += 1

        if wrong_all:
            rel_wrong_all[gold_rel] += 1
            confused_all_counter[(gold_rel, pred_best)] += 1
            head_entity = ' '.join(item['sentence'][item['head'][0]:item['head'][1]])
            tail_entity = ' '.join(item['sentence'][item['tail'][0]:item['tail'][1]])
            error_samples.append({
                'record_type': 'seed_error_sample',
                'dataset': args.dataset,
                'num_unseen_labels': args.num_unseen_labels,
                'ablation': getattr(args, 'ablation', 'none'),
                'seed': current_seed,
                'sample_idx': sample_idx,
                'head_entity': head_entity,
                'tail_entity': tail_entity,
                'sentence': ' '.join(item['sentence']),
                'marked_sentence': ' '.join(add_entity_markers(item['sentence'], item['head'], item['tail'])),
                'gold_relation': gold_rel,
                'predictions_by_epoch': preds_by_epoch,
                'pred_at_best_epoch': pred_best,
                'consistent_wrong_prediction': len(set(preds_by_epoch.values())) == 1,
            })

    per_relation_stats = {}
    for rel in best_ep_res['relations']:
        total = rel_totals[rel]
        w_all = rel_wrong_all[rel]
        w_best = rel_wrong_best[rel]
        per_relation_stats[rel] = {
            'total_samples': total,
            'wrong_all_epochs_count': w_all,
            'wrong_all_epochs_rate': (w_all / total) if total else 0.0,
            'wrong_best_epoch_count': w_best,
            'wrong_best_epoch_rate': (w_best / total) if total else 0.0,
        }

    seed_summary = {
        'record_type': 'seed_summary',
        'dataset': args.dataset,
        'num_unseen_labels': args.num_unseen_labels,
        'ablation': getattr(args, 'ablation', 'none'),
        'seed': current_seed,
        'relations': best_ep_res['relations'],
        'total_samples': len(raw_data),
        'num_wrong_all_epochs': len(error_samples),
        'num_wrong_best_epoch': wrong_best_count,
        'best_epoch': best_ep_res['epoch'],
        'best_epoch_metrics': {
            'precision': best_ep_res['precision'],
            'recall': best_ep_res['recall'],
            'f1': best_ep_res['f1'],
        },
        'last_epoch': last_ep_res['epoch'],
        'last_epoch_metrics': {
            'precision': last_ep_res['precision'],
            'recall': last_ep_res['recall'],
            'f1': last_ep_res['f1'],
        },
        'epoch_metrics': [
            {
                'epoch': r['epoch'],
                'precision': r['precision'],
                'recall': r['recall'],
                'f1': r['f1'],
            }
            for r in epoch_results
        ],
        'confused_pairs_all_epochs': _format_confused_pairs(confused_all_counter),
        'confused_pairs_best_epoch': _format_confused_pairs(confused_best_counter),
        'per_relation_stats': per_relation_stats,
    }

    return {
        'summary': seed_summary,
        'error_samples': error_samples,
        'confused_all_counter': confused_all_counter,
        'confused_best_counter': confused_best_counter,
    }


def build_m_summary(args, all_seed_analyses):
    """Aggregate metrics, relation error rates, confused pairs, and hard errors across seeds."""
    seed_summaries = [item['summary'] for item in all_seed_analyses]
    mean_best = _mean_metrics([s['best_epoch_metrics'] for s in seed_summaries])
    mean_last = _mean_metrics([s['last_epoch_metrics'] for s in seed_summaries])

    rel_agg = defaultdict(lambda: {'total_samples': 0, 'wrong_all_epochs_count': 0, 'wrong_best_epoch_count': 0, 'confused_with': Counter()})
    confused_all_total = Counter()
    confused_all_seeds = defaultdict(set)
    confused_best_total = Counter()
    confused_best_seeds = defaultdict(set)
    all_hard_error_samples = []
    by_sentence_key = defaultdict(list)

    for analysis in all_seed_analyses:
        summary = analysis['summary']
        s_id = summary['seed']
        for rel, stats in summary['per_relation_stats'].items():
            rel_agg[rel]['total_samples'] += stats['total_samples']
            rel_agg[rel]['wrong_all_epochs_count'] += stats['wrong_all_epochs_count']
            rel_agg[rel]['wrong_best_epoch_count'] += stats['wrong_best_epoch_count']

        for (gold_rel, pred_rel), count in analysis['confused_all_counter'].items():
            confused_all_total[(gold_rel, pred_rel)] += count
            confused_all_seeds[(gold_rel, pred_rel)].add(s_id)
            rel_agg[gold_rel]['confused_with'][pred_rel] += count

        for (gold_rel, pred_rel), count in analysis['confused_best_counter'].items():
            confused_best_total[(gold_rel, pred_rel)] += count
            confused_best_seeds[(gold_rel, pred_rel)].add(s_id)

        for err in analysis['error_samples']:
            all_hard_error_samples.append({
                'seed': err['seed'],
                'sample_idx': err['sample_idx'],
                'gold_relation': err['gold_relation'],
                'pred_at_best_epoch': err['pred_at_best_epoch'],
                'consistent_wrong_prediction': err['consistent_wrong_prediction'],
                'head_entity': err['head_entity'],
                'tail_entity': err['tail_entity'],
            })
            key = (err['sentence'], err['head_entity'], err['tail_entity'], err['gold_relation'])
            by_sentence_key[key].append({
                'seed': err['seed'],
                'sample_idx': err['sample_idx'],
                'pred_at_best_epoch': err['pred_at_best_epoch'],
                'predictions_by_epoch': err['predictions_by_epoch'],
            })

    per_relation_stats = {}
    for rel in sorted(rel_agg.keys()):
        data = rel_agg[rel]
        total = data['total_samples']
        w_all = data['wrong_all_epochs_count']
        w_best = data['wrong_best_epoch_count']
        top_confused = [
            {'pred_relation': pred_rel, 'count': cnt}
            for pred_rel, cnt in sorted(data['confused_with'].items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        per_relation_stats[rel] = {
            'total_samples': total,
            'wrong_all_epochs_count': w_all,
            'wrong_all_epochs_rate': (w_all / total) if total else 0.0,
            'wrong_best_epoch_count': w_best,
            'wrong_best_epoch_rate': (w_best / total) if total else 0.0,
            'top_confused_with': top_confused,
        }

    repeated_hard_errors = []
    for (sentence, head_entity, tail_entity, gold_rel), occurrences in by_sentence_key.items():
        distinct_seeds = {occ['seed'] for occ in occurrences}
        if len(distinct_seeds) >= 2:
            repeated_hard_errors.append({
                'sentence': sentence,
                'head_entity': head_entity,
                'tail_entity': tail_entity,
                'gold_relation': gold_rel,
                'num_seeds': len(distinct_seeds),
                'occurrences': occurrences,
            })

    seed_overview = [
        {
            'seed': s['seed'],
            'best_epoch': s['best_epoch'],
            'best_epoch_metrics': s['best_epoch_metrics'],
            'last_epoch_metrics': s['last_epoch_metrics'],
            'total_samples': s['total_samples'],
            'num_wrong_all_epochs': s['num_wrong_all_epochs'],
            'num_wrong_best_epoch': s['num_wrong_best_epoch'],
        }
        for s in seed_summaries
    ]

    return {
        'record_type': 'm_summary',
        'dataset': args.dataset,
        'num_unseen_labels': args.num_unseen_labels,
        'ablation': getattr(args, 'ablation', 'none'),
        'num_seeds': len(seed_summaries),
        'mean_best_epoch_metrics': mean_best,
        'mean_last_epoch_metrics': mean_last,
        'total_hard_error_samples': len(all_hard_error_samples),
        'seed_overview': seed_overview,
        'per_relation_stats': per_relation_stats,
        'confused_relation_pairs_all_epochs': _format_confused_pairs(confused_all_total, confused_all_seeds),
        'confused_relation_pairs_best_epoch': _format_confused_pairs(confused_best_total, confused_best_seeds),
        'all_hard_error_samples': all_hard_error_samples,
        'repeated_hard_errors_across_seeds': repeated_hard_errors,
    }


def _reconstruct_pair_counter(pair_list):
    """Rebuild Counter((gold_rel, pred_rel) -> count) from serialized summary list."""
    counter = Counter()
    for item in pair_list:
        counter[(item['gold_relation'], item['pred_relation'])] += item['count']
    return counter


def load_existing_seed_analyses(output_path):
    """Load validated completed seeds from an existing error-analysis JSONL file."""
    if not os.path.exists(output_path):
        return {}

    summaries_by_seed = {}
    errors_by_seed = defaultdict(list)

    with open(output_path, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            rt = record.get('record_type')
            if rt == 'seed_summary':
                s = record['seed']
                summaries_by_seed[s] = record
                errors_by_seed[s] = []
            elif rt == 'seed_error_sample':
                errors_by_seed[record['seed']].append(record)

    completed = {}
    for s, summary in sorted(summaries_by_seed.items()):
        err_samples = errors_by_seed[s]
        if len(err_samples) != summary.get('num_wrong_all_epochs', -1):
            continue
        completed[s] = {
            'summary': summary,
            'error_samples': err_samples,
            'confused_all_counter': _reconstruct_pair_counter(summary.get('confused_pairs_all_epochs', [])),
            'confused_best_counter': _reconstruct_pair_counter(summary.get('confused_pairs_best_epoch', [])),
        }
    return completed


def _write_seed_records(f, seed_analysis):
    """Write a seed_summary record and its seed_error_sample records to JSONL."""
    f.write(json.dumps(seed_analysis['summary'], ensure_ascii=False) + '\n')
    for err in seed_analysis['error_samples']:
        f.write(json.dumps(err, ensure_ascii=False) + '\n')


def encoder_filename_tag(encoder_name):
    """Convert a Hub model ID or local encoder path into a safe filename tag."""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', encoder_name).strip('._')[-80:] or 'model'


def resolve_checkpoint_dir(args):
    """Keep each backbone, ablation, source dataset, and m split's checkpoints separate."""
    return (CROSS_DOMAIN_CHECKPOINT_ROOT / encoder_filename_tag(args.encoder_name) /
            args.ablation / args.dataset / args.num_unseen_labels)


def cross_domain_evaluation_signature(args, setting, current_seed):
    """Invalidate cached test scores when the dataset, prompts or batching changes."""
    folder = DATA_DIR / setting.dataset / setting.num_unseen_labels / f'seed_{current_seed}'
    digest = hashlib.sha256()
    for path in (folder / 'test.json', folder / 'test_labels.json',
                 DATA_DIR / setting.dataset / f'{setting.dataset}_prompts.json'):
        digest.update(path.read_bytes())
        digest.update(b'\0')
    evaluation_config = {name: getattr(args, name) for name in
                         ('encoder_name', 'ablation', 'dataset', 'num_unseen_labels',
                          'hidden_size', 'max_length', 'eval_batch_size')}
    evaluation_config['checkpoint_path'] = str((resolve_checkpoint_dir(args) / f'seed_{current_seed}.pt').resolve())
    digest.update(json.dumps(evaluation_config, sort_keys=True).encode('utf-8'))
    return digest.hexdigest()


def resolve_error_output_path(args, source_dataset='fewrel'):
    """Resolve JSONL error-analysis path matching logs/gnsr_<dataset>_m<unseen_m>.jsonl."""
    if args.error_output:
        if getattr(args, 'cross_domain', False):
            return args.error_output.format(dataset=args.dataset,
                                            m=args.num_unseen_labels.replace('unseen_', ''),
                                            model=encoder_filename_tag(args.encoder_name))
        return args.error_output
    m_tag = args.num_unseen_labels.replace('unseen_', '')
    ablation = getattr(args, 'ablation', 'none')
    suffix = '' if ablation == 'none' else f'_{ablation}'
    if getattr(args, 'cross_domain', False):
        model_tag = encoder_filename_tag(args.encoder_name)
        return f'./logs/gnsr_{model_tag}_{source_dataset}_m{m_tag}_to_{args.dataset}_m{m_tag}{suffix}.jsonl'
    return f"./logs/gnsr_{args.dataset}_m{m_tag}{suffix}.jsonl"


def cross_domain_settings(args):
    m = int(args.num_unseen_labels.replace('unseen_', ''))
    settings = []
    for domain, m_values in TEST_SETTINGS.items():
        if m in m_values:
            target_args = copy(args)
            target_args.dataset = domain
            target_args.num_unseen_labels = args.num_unseen_labels
            settings.append(target_args)
    if not settings:
        raise ValueError(f'No cross-domain target settings configured for {args.num_unseen_labels}')
    required = [DATA_DIR / args.dataset / f'{args.dataset}_prompts.json']
    for s in range(args.num_seeds):
        folder = DATA_DIR / args.dataset / args.num_unseen_labels / f'seed_{s}'
        required.extend(folder / name for name in
                        ('train.json', 'train_labels.json', 'test.json', 'test_labels.json'))
    for setting in settings:
        required.append(DATA_DIR / setting.dataset / f'{setting.dataset}_prompts.json')
        for s in range(args.num_seeds):
            folder = DATA_DIR / setting.dataset / setting.num_unseen_labels / f'seed_{s}'
            required.extend([folder / 'test.json', folder / 'test_labels.json'])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing. Run python preprocess_cross_domain.py first.')
    return settings


def write_cross_domain_scores(run_config, settings, completed, started_at, elapsed_seconds):
    """Export source test history and target scores from checkpoints selected by source test F1."""
    finished_at = datetime.now(started_at.tzinfo)
    model_tag = encoder_filename_tag(run_config['encoder_name'])
    source_dataset = run_config['dataset']
    m_tag = run_config['num_unseen_labels'].replace('unseen_', '')
    m_val = int(m_tag)
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = SCORE_DIR / f'scores_cross_domain_{model_tag}_{source_dataset}_m{m_tag}_{started_at:%Y%m%d_%H%M%S_%f}.csv'
    config_columns = {
        name: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        for name, value in run_config.items()
    }
    common = {
        **config_columns,
        'source_dataset': source_dataset,
        'selection_metric': f'{source_dataset}_test_f1',
        'run_started_at': started_at.isoformat(timespec='microseconds'),
        'run_finished_at': finished_at.isoformat(timespec='microseconds'),
        'run_duration_seconds': round(elapsed_seconds, 3),
    }
    fields = [
        'row_type', 'encoder_name', 'source_dataset', 'test_dataset', 'm', 'seed',
        'epoch', 'is_selected_epoch', 'precision', 'recall', 'f1', 'source_f1',
        'selection_metric', 'checkpoint',
        'run_started_at', 'run_finished_at', 'run_duration_seconds',
        *[name for name in config_columns if name != 'encoder_name'],
    ]
    with output_path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        first_key = (settings[0].dataset, settings[0].num_unseen_labels)
        source_summaries = [completed[first_key][s]['summary'] for s in range(run_config['num_seeds'])]
        for summary in source_summaries:
            for metrics in summary['source_epoch_metrics']:
                writer.writerow({
                    **common, **metrics,
                    'row_type': 'source_test_epoch', 'test_dataset': source_dataset,
                    'm': m_val, 'seed': summary['seed'], 'epoch': metrics['epoch'] + 1,
                    'is_selected_epoch': metrics['epoch'] == summary['selected_epoch'],
                    'source_f1': metrics['f1'], 'checkpoint': summary['checkpoint'],
                })
        selected_source_epochs = {summary['selected_epoch'] + 1 for summary in source_summaries}
        mean_source_best = _mean_metrics([summary['best_source_metrics'] for summary in source_summaries])
        writer.writerow({
            **common, **mean_source_best,
            'row_type': 'mean_source_best', 'test_dataset': source_dataset,
            'm': m_val, 'seed': 'mean', 'is_selected_epoch': True,
            'source_f1': mean_source_best['f1'],
            'epoch': next(iter(selected_source_epochs)) if len(selected_source_epochs) == 1 else '',
        })
        for setting in settings:
            key = (setting.dataset, setting.num_unseen_labels)
            summaries = [completed[key][s]['summary'] for s in range(run_config['num_seeds'])]
            target = {'test_dataset': setting.dataset,
                      'm': int(setting.num_unseen_labels.replace('unseen_', ''))}
            for summary in summaries:
                writer.writerow({
                    **common, **target, **summary['selected_epoch_metrics'],
                    'row_type': 'seed_selected', 'seed': summary['seed'],
                    'epoch': summary['selected_epoch'] + 1, 'is_selected_epoch': True,
                    'source_f1': summary['best_source_metrics']['f1'],
                    'checkpoint': summary['checkpoint'],
                })
            selected_epochs = {summary['selected_epoch'] + 1 for summary in summaries}
            writer.writerow({
                **common, **target,
                **_mean_metrics([summary['selected_epoch_metrics'] for summary in summaries]),
                'row_type': 'mean_source_selected', 'seed': 'mean', 'is_selected_epoch': True,
                'source_f1': sum(summary['best_source_metrics']['f1'] for summary in summaries) / len(summaries),
                'epoch': next(iter(selected_epochs)) if len(selected_epochs) == 1 else '',
            })
    print(f'Cross-domain score CSV: {output_path}')
    return output_path


def run_cross_domain(args):
    started_at = datetime.now(timezone(timedelta(hours=7)))
    run_timer = time.perf_counter()
    run_config = {name: value for name, value in vars(args).items() if name != 'seed'}
    settings = cross_domain_settings(args)
    checkpoint_dir = resolve_checkpoint_dir(args)
    m_val = int(args.num_unseen_labels.replace('unseen_', ''))
    source_splits = {}
    for s in range(args.num_seeds):
        folder = DATA_DIR / args.dataset / args.num_unseen_labels / f'seed_{s}'
        split = {}
        for name in ('train', 'test'):
            with (folder / f'{name}_labels.json').open(encoding='utf-8') as stream:
                split[f'{name}_relations'] = json.load(stream)
        if (len(split['test_relations']) != m_val or
                len(set(split['test_relations'])) != m_val or
                set(split['train_relations']) & set(split['test_relations'])):
            raise ValueError(f'{folder}: expected {m_val} test relations disjoint from train')
        source_splits[s] = split
    evaluation_signatures = {}
    for setting in settings:
        for s in range(args.num_seeds):
            path = DATA_DIR / setting.dataset / setting.num_unseen_labels / f'seed_{s}' / 'test_labels.json'
            with path.open(encoding='utf-8') as stream:
                test_relations = set(json.load(stream))
            source_relations = (set(source_splits[s]['train_relations']) |
                                set(source_splits[s]['test_relations']))
            overlap = test_relations & source_relations
            if overlap:
                raise ValueError(f'{setting.dataset} {setting.num_unseen_labels}/seed_{s} has '
                                 f'{args.dataset} relation overlap: {sorted(overlap)}.')
            key = (setting.dataset, setting.num_unseen_labels, s)
            evaluation_signatures[key] = cross_domain_evaluation_signature(args, setting, s)
    for s in range(args.num_seeds):
        checkpoint = checkpoint_dir / f'seed_{s}.pt'
        if checkpoint.exists() and not args.resume:
            raise FileExistsError(f'{checkpoint} already exists; pass --resume to reuse it '
                                  'or remove it to retrain from scratch.')

    completed, paths = {}, {}
    for setting in settings:
        key = (setting.dataset, setting.num_unseen_labels)
        path = resolve_error_output_path(setting, source_dataset=args.dataset)
        paths[key] = path
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        existing = load_existing_seed_analyses(path) if args.resume else {}
        completed[key] = {
            s: analysis for s, analysis in existing.items()
            if s in source_splits and
            analysis['summary'].get('protocol') == CROSS_DOMAIN_PROTOCOL and
            analysis['summary'].get('source_dataset') == args.dataset and
            analysis['summary'].get('source_num_unseen_labels') == args.num_unseen_labels and
            analysis['summary'].get('source_split') == source_splits[s] and
            analysis['summary'].get('encoder_name') == args.encoder_name and
            analysis['summary'].get('ablation') == args.ablation and
            analysis['summary'].get('evaluation_signature') == evaluation_signatures[(*key, s)] and
            analysis['summary'].get('num_epochs_trained') == args.num_epochs
        }
        with open(path, 'w', encoding='utf-8') as stream:
            for s, analysis in sorted(completed[key].items()):
                if s < args.num_seeds:
                    _write_seed_records(stream, analysis)

    for s in range(args.num_seeds):
        pending = [setting for setting in settings
                   if s not in completed[(setting.dataset, setting.num_unseen_labels)]]
        if not pending:
            print(f'Skipping completed cross-domain seed: {s}')
            continue
        args.seed = s
        trainer = Trainer(args)
        checkpoint = checkpoint_dir / f'seed_{s}.pt'

        if args.resume and checkpoint.is_file():
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved.get('protocol') != CROSS_DOMAIN_PROTOCOL:
                raise ValueError(f'Checkpoint protocol mismatch: {checkpoint}; remove it to retrain.')
            if saved['source_split'] != source_splits[s]:
                raise ValueError(f'Train/test relation split differs from checkpoint: {checkpoint}')
            for name in ('encoder_name', 'hidden_size', 'ablation', 'max_length', 'dataset', 'num_unseen_labels'):
                if saved['args'][name] != getattr(args, name):
                    raise ValueError(f'Checkpoint {name}={saved["args"][name]!r}; '
                                     f'current argument is {getattr(args, name)!r}')
            if saved['seed'] != s:
                raise ValueError(f'Checkpoint seed mismatch: {checkpoint}')
            if saved['num_epochs_trained'] != args.num_epochs:
                raise ValueError(f'Checkpoint epoch count differs ({saved["num_epochs_trained"]} vs {args.num_epochs}); '
                                 f'remove {checkpoint} to retrain.')
            trainer.model.load_state_dict(saved['model'])
            del saved['model']
            print(f'Resuming from best-{args.dataset}-test checkpoint: {checkpoint}, epoch={saved["epoch"] + 1}')
        else:
            source_history = []
            best = {'epoch': None, 'metrics': None, 'model': None}

            def evaluate_source_test(epoch):
                result = trainer.evaluate(epoch, 'test')
                metrics = {name: result[name] for name in ('epoch', 'precision', 'recall', 'f1')}
                source_history.append(metrics)
                if best['metrics'] is None or metrics['f1'] > best['metrics']['f1']:
                    best.update(epoch=epoch, metrics=metrics,
                                model={name: value.detach().cpu().clone()
                                       for name, value in trainer.model.state_dict().items()})
                return metrics

            trainer.train(epoch_callback=evaluate_source_test)
            saved = {'model': best.pop('model'), 'seed': s, 'epoch': best['epoch'],
                     'args': dict(vars(args)), 'protocol': CROSS_DOMAIN_PROTOCOL,
                     'num_epochs_trained': args.num_epochs, 'source_split': source_splits[s],
                     'source_test_metrics': best['metrics'], 'source_epoch_metrics': source_history}
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix('.pt.tmp')
            torch.save(saved, temporary)
            os.replace(temporary, checkpoint)
            trainer.model.load_state_dict(saved['model'])
            del saved['model']
            print(f'Selected epoch {saved["epoch"] + 1} by {args.dataset} test '
                  f'F1={saved["source_test_metrics"]["f1"]:.6f}')

        for setting in pending:
            setting.seed = s
            key = (setting.dataset, setting.num_unseen_labels)
            result = trainer.evaluate_preserving_rng(saved['epoch'], 'test', eval_args=setting)
            analysis = build_seed_analysis(setting, s, [result])
            analysis['summary'].update(source_dataset=args.dataset,
                                       source_num_unseen_labels=args.num_unseen_labels,
                                       cross_domain=True,
                                       checkpoint=str(checkpoint),
                                       evaluation_epochs=[saved['epoch']],
                                       protocol=CROSS_DOMAIN_PROTOCOL, encoder_name=args.encoder_name,
                                       evaluation_signature=evaluation_signatures[(*key, s)],
                                       source_split=source_splits[s], num_epochs_trained=saved['num_epochs_trained'],
                                       selection_metric=f'{args.dataset}_test_f1', selected_epoch=saved['epoch'],
                                       selected_epoch_metrics={name: result[name] for name in ('precision', 'recall', 'f1')},
                                       best_source_metrics=saved['source_test_metrics'],
                                       source_epoch_metrics=saved['source_epoch_metrics'])
            completed[key][s] = analysis
            with open(paths[key], 'a', encoding='utf-8') as stream:
                _write_seed_records(stream, analysis)
        del trainer, result, saved
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _evict_torch_so_page_cache()

    first_key = (settings[0].dataset, settings[0].num_unseen_labels)
    mean_source_best = _mean_metrics([
        completed[first_key][s]['summary']['best_source_metrics'] for s in range(args.num_seeds)
    ])
    print(args.dataset, args.num_unseen_labels, 'mean best-epoch metrics:', mean_source_best)

    for setting in settings:
        key = (setting.dataset, setting.num_unseen_labels)
        analyses = [completed[key][s] for s in range(args.num_seeds)]
        summary = build_m_summary(setting, analyses)
        summary.update(source_dataset=args.dataset,
                       source_num_unseen_labels=args.num_unseen_labels,
                       cross_domain=True,
                       encoder_name=args.encoder_name,
                       protocol=CROSS_DOMAIN_PROTOCOL, selection_metric=f'{args.dataset}_test_f1',
                       mean_source_selected_metrics=_mean_metrics([
                           analysis['summary']['selected_epoch_metrics'] for analysis in analyses]))
        with open(paths[key], 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + '\n')
        print(setting.dataset, setting.num_unseen_labels,
              'mean source-selected checkpoint metrics:', summary['mean_source_selected_metrics'])

    return write_cross_domain_scores(run_config, settings, completed, started_at,
                                     time.perf_counter() - run_timer)


if __name__ == '__main__':
    args = parsers()
    if args.cross_domain:
        run_cross_domain(args)
        sys.exit(0)

    output_path = resolve_error_output_path(args)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    if getattr(args, 'resume', False) and os.path.exists(output_path):
        completed_seeds = load_existing_seed_analyses(output_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            for s in sorted(completed_seeds):
                _write_seed_records(f, completed_seeds[s])
            f.flush()
    else:
        completed_seeds = {}
        with open(output_path, 'w', encoding='utf-8'):
            pass

    all_seed_analyses = []
    for s in range(args.num_seeds):
        if s in completed_seeds:
            print(f'Skipping completed seed: {s} (resumed from {output_path})')
            all_seed_analyses.append(completed_seeds[s])
            continue

        args.seed = s
        trainer = Trainer(args)
        epoch_results = trainer.train()

        seed_analysis = build_seed_analysis(args, s, epoch_results)
        all_seed_analyses.append(seed_analysis)

        with open(output_path, 'a', encoding='utf-8') as f:
            _write_seed_records(f, seed_analysis)
            f.flush()

        del trainer
        del epoch_results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _evict_torch_so_page_cache()

    m_summary = build_m_summary(args, all_seed_analyses)
    with open(output_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(m_summary, ensure_ascii=False) + '\n')
        f.flush()