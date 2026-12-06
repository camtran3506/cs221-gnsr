"""Prepare FewRel -> PubMed/NYT using only the Python standard library."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from urllib.request import urlopen


BASE_URL = 'https://raw.githubusercontent.com/thunlp/FewRel/master/data/'
TEST_SETTINGS = {'pubmed': (5, 10), 'nyt': (5, 10)}
EXPECTED_TARGET_RELATIONS = {'pubmed': 10, 'nyt': 25}
WIKI_FILES = {'train_wiki.json': 64, 'val_wiki.json': 16}
NUM_DEV_RELATIONS = 5

# Templates preserve the h/t order in the released data. PubMed's h/t order
# is reversed relative to the direction suggested by its relation names.
# Values are (positive, negative); existing FewRel templates take precedence.
PUBMED_TEMPLATES = {
    'biological_process_involves_gene_product': (
        '[TAIL] ( a biological process ) involves the gene product [HEAD] ( a gene or protein ) .',
        '[TAIL] ( a biological process ) does not involve the gene product [HEAD] ( a gene or protein ) .'),
    'causative_agent_of': (
        '[TAIL] ( a causative agent ) causes [HEAD] ( a disease or disorder ) .',
        '[TAIL] ( a causative agent ) does not cause [HEAD] ( a disease or disorder ) .'),
    'classified_as': (
        '[TAIL] ( a biological entity ) is classified as [HEAD] ( a biological class or category ) .',
        '[TAIL] ( a biological entity ) is not classified as [HEAD] ( a biological class or category ) .'),
    'gene_found_in_organism': (
        '[TAIL] ( a gene or protein ) is found in [HEAD] ( an organism ) .',
        '[TAIL] ( a gene or protein ) is not found in [HEAD] ( an organism ) .'),
    'gene_plays_role_in_process': (
        '[TAIL] ( a gene or protein ) plays a role in [HEAD] ( a biological process ) .',
        '[TAIL] ( a gene or protein ) does not play a role in [HEAD] ( a biological process ) .'),
    'ingredient_of': (
        '[TAIL] ( a substance ) is an ingredient of [HEAD] ( a drug or preparation ) .',
        '[TAIL] ( a substance ) is not an ingredient of [HEAD] ( a drug or preparation ) .'),
    'inheritance_type_of': (
        '[TAIL] ( an inheritance pattern ) is the inheritance type of [HEAD] ( a disease or trait ) .',
        '[TAIL] ( an inheritance pattern ) is not the inheritance type of [HEAD] ( a disease or trait ) .'),
    'is_normal_tissue_origin_of_disease': (
        '[TAIL] ( a normal tissue ) is the tissue of origin of [HEAD] ( a disease ) .',
        '[TAIL] ( a normal tissue ) is not the tissue of origin of [HEAD] ( a disease ) .'),
    'is_primary_anatomic_site_of_disease': (
        '[TAIL] ( an anatomical site ) is the primary anatomical site of [HEAD] ( a disease ) .',
        '[TAIL] ( an anatomical site ) is not the primary anatomical site of [HEAD] ( a disease ) .'),
    'occurs_in': (
        '[TAIL] ( a disease or biological phenomenon ) occurs in [HEAD] ( an anatomical site , organism or population ) .',
        '[TAIL] ( a disease or biological phenomenon ) does not occur in [HEAD] ( an anatomical site , organism or population ) .'),
}

NYT_TEMPLATES = {
    'P1056': ('[HEAD] ( an organization or producer ) produces [TAIL] ( a product or material ) .',
              '[HEAD] ( an organization or producer ) does not produce [TAIL] ( a product or material ) .'),
    'P108': ('[HEAD] ( a person ) works for [TAIL] ( an employer ) .',
             '[HEAD] ( a person ) does not work for [TAIL] ( an employer ) .'),
    'P1441': ('[HEAD] ( an entity or character ) appears in [TAIL] ( a work ) .',
              '[HEAD] ( an entity or character ) does not appear in [TAIL] ( a work ) .'),
    'P161': ('[HEAD] ( a film or production ) has cast member [TAIL] ( an actor ) .',
             '[HEAD] ( a film or production ) does not have cast member [TAIL] ( an actor ) .'),
    'P162': ('[HEAD] ( a work or production ) was produced by [TAIL] ( a producer ) .',
             '[HEAD] ( a work or production ) was not produced by [TAIL] ( a producer ) .'),
    'P166': ('[HEAD] ( a person or organization ) received [TAIL] ( an award ) .',
             '[HEAD] ( a person or organization ) did not receive [TAIL] ( an award ) .'),
    'P171': ('[HEAD] ( a taxon ) has parent taxon [TAIL] ( a broader taxon ) .',
             '[HEAD] ( a taxon ) does not have parent taxon [TAIL] ( a broader taxon ) .'),
    'P172': ('[HEAD] ( a person ) belongs to [TAIL] ( an ethnic group ) .',
             '[HEAD] ( a person ) does not belong to [TAIL] ( an ethnic group ) .'),
    'P186': ('[HEAD] ( an object or product ) is made from [TAIL] ( a material ) .',
             '[HEAD] ( an object or product ) is not made from [TAIL] ( a material ) .'),
    'P272': ('[HEAD] ( a work ) was produced by [TAIL] ( a production company ) .',
             '[HEAD] ( a work ) was not produced by [TAIL] ( a production company ) .'),
    'P344': ('[HEAD] ( a film ) has director of photography [TAIL] ( a cinematographer ) .',
             '[HEAD] ( a film ) does not have director of photography [TAIL] ( a cinematographer ) .'),
    'P414': ('[HEAD] ( a company ) is listed on [TAIL] ( a stock exchange ) .',
             '[HEAD] ( a company ) is not listed on [TAIL] ( a stock exchange ) .'),
    'P452': ('[HEAD] ( an organization ) operates in [TAIL] ( an industry ) .',
             '[HEAD] ( an organization ) does not operate in [TAIL] ( an industry ) .'),
    'P50': ('[HEAD] ( a written work ) was written by [TAIL] ( an author ) .',
            '[HEAD] ( a written work ) was not written by [TAIL] ( an author ) .'),
    'P509': ('[HEAD] ( a person ) died from [TAIL] ( a cause of death ) .',
             '[HEAD] ( a person ) did not die from [TAIL] ( a cause of death ) .'),
    'P54': ('[HEAD] ( an athlete ) is or was a member of [TAIL] ( a sports team ) .',
            '[HEAD] ( an athlete ) is not and was not a member of [TAIL] ( a sports team ) .'),
    'P749': ('[HEAD] ( an organization ) has parent organization [TAIL] ( an organization ) .',
             '[HEAD] ( an organization ) does not have parent organization [TAIL] ( an organization ) .'),
}


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.write('\n')


def load_raw(raw_dir, name):
    path = raw_dir / name
    if not path.exists():
        print(f'Downloading {BASE_URL + name}')
        with urlopen(BASE_URL + name, timeout=120) as response:
            data = json.load(response)
        write_json(path, data)
    return read_json(path)


def validate_sample(sample):
    tokens = sample['sentence']
    if not tokens or not all(isinstance(token, str) for token in tokens):
        raise ValueError('Expected a nonempty list of sentence tokens')
    for entity in ('head', 'tail'):
        start, end = sample[entity]
        if not 0 <= start < end <= len(tokens):
            raise ValueError(f'Invalid {entity} span: {sample}')


def convert_sample(item, relation):
    spans = []
    for entity in ('h', 't'):
        # Same convention as FewRel: first mention, zero-based, exclusive end.
        indices = item[entity][2][0]
        if indices != list(range(min(indices), max(indices) + 1)):
            raise ValueError(f'Noncontiguous entity mention: {indices}')
        spans.append([indices[0], indices[-1] + 1])
    sample = {'sentence': item['tokens'], 'head': spans[0], 'tail': spans[1],
              'relation': relation}
    validate_sample(sample)
    return sample


def prepare(data_dir, raw_dir, num_seeds):
    if num_seeds < 1:
        raise ValueError('num_seeds must be positive')
    source_prompts = read_json(data_dir / 'fewrel/fewrel_prompts.json')
    prompt_lookup = {item['relation']: item for item in source_prompts}
    names = load_raw(raw_dir, 'pid2name.json')
    source, relation_ids, source_files = [], {}, {}
    for name, expected_relations in WIKI_FILES.items():
        raw = load_raw(raw_dir, name)
        if len(raw) != expected_relations or any(len(items) != 700 for items in raw.values()):
            raise ValueError(f'Expected {expected_relations} relations x 700 samples in {name}')
        if set(raw) & set(relation_ids):
            raise ValueError('train_wiki and val_wiki must have disjoint relation IDs')
        for relation_id, items in sorted(raw.items()):
            relation = names[relation_id][0]
            relation_ids[relation_id] = relation
            source.extend(convert_sample(item, relation) for item in items)
        source_files[name] = {'relations': len(raw),
                              'samples': sum(len(items) for items in raw.values())}
    counts = Counter(item['relation'] for item in source)
    if len(source) != 56000 or len(counts) != 80 or set(counts.values()) != {700}:
        raise ValueError('Expected all FewRel data: 80 relations x 700 samples')
    # P449 is called "original network" in the official pid2name.json and
    # "original broadcaster" in the legacy prompts. Keep legacy files intact.
    if 'original network' not in prompt_lookup and 'original broadcaster' in prompt_lookup:
        prompt_lookup['original network'] = dict(prompt_lookup['original broadcaster'],
                                                  relation='original network')
    missing = set(counts) - set(prompt_lookup)
    if missing:
        raise ValueError(f'FewRel prompts missing for official relation names: {sorted(missing)}')
    source_prompts = [prompt_lookup[relation] for relation in sorted(counts)]
    write_json(data_dir / 'fewrel/all/train.json', source)
    write_json(data_dir / 'fewrel/all/train_labels.json', sorted(counts))
    write_json(data_dir / 'fewrel/all/fewrel_prompts.json', source_prompts)

    manifest = {'source': {'dataset': 'fewrel', 'samples': len(source),
                           'relations': len(counts), 'path': 'fewrel/all/train.json',
                           'prompts_path': 'fewrel/all/fewrel_prompts.json',
                           'raw_urls': [BASE_URL + name for name in WIKI_FILES],
                           'files': source_files, 'relation_ids': relation_ids},
                'num_seeds': num_seeds, 'targets': {}}
    manifest['source'].update(num_dev_relations=NUM_DEV_RELATIONS, splits={})
    for seed in range(num_seeds):
        labels = sorted(counts)
        random.Random(seed).shuffle(labels)
        dev_labels = labels[:NUM_DEV_RELATIONS]
        train_labels = sorted(labels[NUM_DEV_RELATIONS:])
        dev_set = set(dev_labels)
        train = [item for item in source if item['relation'] not in dev_set]
        dev = [item for item in source if item['relation'] in dev_set]
        folder = data_dir / 'fewrel/cross_domain' / f'seed_{seed}'
        write_json(folder / 'train.json', train)
        write_json(folder / 'train_labels.json', train_labels)
        write_json(folder / 'dev.json', dev)
        write_json(folder / 'dev_labels.json', dev_labels)
        manifest['source']['splits'][f'seed_{seed}'] = {
            'train_samples': len(train), 'dev_samples': len(dev),
            'train_relations': train_labels, 'dev_relations': dev_labels,
        }
    for domain, m_values in TEST_SETTINGS.items():
        raw = load_raw(raw_dir, f'val_{domain}.json')
        if len(raw) != EXPECTED_TARGET_RELATIONS[domain] or any(len(items) != 100 for items in raw.values()):
            raise ValueError(f'Unexpected number of relations/samples in {domain}')
        by_relation, prompts, relation_ids = {}, [], {}
        for relation_id, items in sorted(raw.items()):
            relation = names[relation_id][0] if domain == 'nyt' else relation_id
            if relation in by_relation:
                raise ValueError(f'Duplicate relation name: {relation}')
            by_relation[relation] = [convert_sample(item, relation) for item in items]
            relation_ids[relation_id] = relation
            if domain == 'nyt' and relation in prompt_lookup:
                prompts.append(prompt_lookup[relation])
            else:
                templates = NYT_TEMPLATES if domain == 'nyt' else PUBMED_TEMPLATES
                positive, negative = templates[relation_id]
                prompts.append({'relation': relation, 'positive_template': positive,
                                'negative_template': negative})
        write_json(data_dir / domain / f'{domain}_prompts.json', prompts)
        target = {'raw_url': BASE_URL + f'val_{domain}.json',
                  'relation_ids': relation_ids,
                  'overlapping_source_relations': sorted(set(by_relation) & set(counts)),
                  'splits': {}}
        if domain == 'nyt':
            target['small_m_policy'] = 'exclude_all_fewrel_relations'
            target['eligible_small_m_relations'] = sorted(set(by_relation) - set(counts))
        for seed in range(num_seeds):
            labels = sorted(by_relation)
            random.Random(seed).shuffle(labels)
            unseen_labels = [relation for relation in labels if relation not in counts]
            for m in m_values:
                # NYT settings exclude every FewRel label, including dev.
                pool = unseen_labels if domain == 'nyt' else labels
                if len(pool) < m:
                    raise ValueError(f'{domain}: only {len(pool)} eligible relations for m={m}')
                selected = pool[:m]
                test = [item for relation in selected for item in by_relation[relation]]
                folder = data_dir / domain / f'unseen_{m}' / f'seed_{seed}'
                write_json(folder / 'test.json', test)
                write_json(folder / 'test_labels.json', selected)
                source_split = manifest['source']['splits'][f'seed_{seed}']
                target['splits'][f'unseen_{m}/seed_{seed}'] = {
                    'samples': len(test), 'relations': selected,
                    'overlapping_train_relations': sorted(set(selected) & set(source_split['train_relations'])),
                    'overlapping_dev_relations': sorted(set(selected) & set(source_split['dev_relations'])),
                }
        manifest['targets'][domain] = target
        print(f'{domain}: {len(raw)} relations; m={list(m_values)}; seeds=0..{num_seeds - 1}')
    write_json(data_dir / 'cross_domain_manifest.json', manifest)
    print(f'FewRel per seed: train={len(source) - NUM_DEV_RELATIONS * 700} samples / '
          f'{len(counts) - NUM_DEV_RELATIONS} relations; '
          f'dev={NUM_DEV_RELATIONS * 700} samples / {NUM_DEV_RELATIONS} relations')
    print('NYT relations also seen in FewRel:',
          manifest['targets']['nyt']['overlapping_source_relations'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', type=Path, default=Path('Datasets'))
    parser.add_argument('--raw_dir', type=Path, default=None,
                        help='Directory with official JSON files; missing files are downloaded')
    parser.add_argument('--num_seeds', type=int, default=5)
    args = parser.parse_args()
    prepare(args.data_dir, args.raw_dir or args.data_dir / 'raw/fewrel', args.num_seeds)
