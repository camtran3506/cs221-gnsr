import argparse

def parsers():
    parser = argparse.ArgumentParser(description='G-NSR model of argparse')

    parser.add_argument('--encoder_name', type=str, default='google-bert/bert-base-uncased')
    parser.add_argument('--dataset', type=str, default='fewrel')
    parser.add_argument('--select_by_dev', action='store_true',
                        help='In-domain: select best checkpoint per seed by dev F1, then evaluate that checkpoint on test')
    parser.add_argument('--cross_domain', action='store_true',
                        help='Cross-domain: train FewRel with 5 held-out dev relations, select best checkpoint by FewRel dev F1, then test on PubMed and NYT')
    parser.add_argument('--num_unseen_labels', type=str, default='unseen_5')
    parser.add_argument('--num_seeds', type=int, default=5)
    parser.add_argument('--num_epochs', type=int, default=3)
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--eval_batch_size', type=int, default=32)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--encoder_lr', type=float, default=5e-5)
    parser.add_argument('--others_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--max_relations', type=int, default=4)
    parser.add_argument('--zeta_1', type=float, default=0.5)
    parser.add_argument('--zeta_2', type=float, default=1.0)
    parser.add_argument('--error_output', type=str, default=None,
                        help='JSONL path; cross-domain supports {model}, {dataset}, and {m}')
    parser.add_argument(
        '--ablation',
        type=str,
        default='none',
        choices=[
            'none',
            'wo_duality',
            'wo_type_constraints',
            'wo_both',
            'wo_implication_loss',
            'wo_reasoner',
            'wo_local',
        ],
    )
    parser.add_argument('--resume', action='store_true')

    args = parser.parse_args()
    if args.num_seeds < 1 or args.num_epochs < 1:
        parser.error('--num_seeds and --num_epochs must be positive')
    if args.cross_domain and args.dataset != 'fewrel':
        parser.error('--cross_domain trains on FewRel; use --dataset fewrel')
    if args.cross_domain and args.error_output:
        if '{dataset}' not in args.error_output or '{m}' not in args.error_output:
            parser.error('Cross-domain --error_output must contain {dataset} and {m}')
    return args