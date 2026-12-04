'''
Turns the stored experiment results into the tables and figures of the report.

It only READS result files (`<root>/<task>/<name>/result.pkl`), so it can be run at any time,
also while other experiments are still training, and as often as needed.  Experiments that
are not finished yet are simply left out.  Everything is written atomically to
`<root>/report/`.

Files:
    table_classification.csv, table_classification_mean.csv (mean and std over seeds)
    confusion_matrices.json, mcnemar_vs_baseline.csv, accuracy_by_rating.csv
    table_generation.csv, table_generation_mean.csv, samples_table.md, samples_table.csv
    fig_learning_curves_classification_*.png, fig_learning_curves_generation.png,
    fig_architecture.png, epoch_summary_classification.csv, epoch_summary_generation.csv
'''

import csv
import math
import os

import numpy as np

from local_code.stage_4_code.Checkpoint import atomic_write, atomic_write_json
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_4_code.Experiment_Runner import jsonable, load_result
from local_code.stage_4_code.Plot_Figure import architecture_diagram
from local_code.stage_4_code.Plot_Learning_Curve import (save_learning_curves,
                                                         save_loss_and_accuracy,
                                                         write_epoch_summary)


def _write_csv(path, header, rows):
    def writer(file):
        out = csv.writer(file)
        out.writerow(header)
        out.writerows(rows)
    atomic_write(path, writer, mode='w')


def _collect(root, task, specs):
    found = []
    for spec in specs:
        if spec['task'] != task:
            continue
        payload = load_result(root, task, spec['name'])
        if payload is not None:
            found.append((spec, payload))
    return found


def _mean_std(values):
    values = [value for value in values if value is not None and value == value]
    if not values:
        return '', ''
    return round(float(np.mean(values)), 4), round(float(np.std(values)), 4) if len(values) > 1 else 0.0


def build_reports(root, specs, baseline_classification='gru_last', figure_units=('rnn', 'gru', 'lstm')):
    out = os.path.join(root, 'report')
    os.makedirs(out, exist_ok=True)
    classification = _collect(root, 'classification', specs)
    generation = _collect(root, 'generation', specs)
    print('report: ' + str(len(classification)) + ' classification and ' + str(len(generation))
          + ' generation experiments are finished')
    if classification:
        _classification_reports(out, classification, baseline_classification, figure_units)
    if generation:
        _generation_reports(out, generation, figure_units)
    _architecture(out, classification, generation)
    return out


# ----------------------------------------------------------------------------------------
def _classification_reports(out, finished, baseline_name, figure_units):
    header = ['name', 'base_name', 'seed', 'accuracy', 'ci95_low', 'ci95_high', 'precision_pos',
              'recall_pos', 'f1_pos', 'f1_macro', 'predicted_positive_percent', 'params',
              'best_epoch', 'epochs_run', 'best_val_accuracy', 'test_loss', 'time_per_epoch_s',
              'training_time_s']
    rows, by_base = [], {}
    matrices = {}
    for spec, payload in finished:
        m, r = payload['metrics'], payload['result']
        row = [spec['name'], spec.get('base_name', spec['name']), spec['seed'],
               round(100 * m['accuracy'], 2), round(100 * m['accuracy_ci95'][0], 2),
               round(100 * m['accuracy_ci95'][1], 2), round(100 * m['precision'], 2),
               round(100 * m['recall'], 2), round(100 * m['f1'], 2), round(100 * m['f1_macro'], 2),
               round(100 * m['predicted_positive_rate'], 1), r['config']['trainable_parameters'],
               r['best_epoch'], r['n_epochs_run'],
               round(100 * r['best_val_accuracy'], 2) if r['best_val_accuracy'] is not None else '',
               round(r['test_loss'], 4), round(r['time_per_epoch'], 1), round(r['training_time'], 1)]
        rows.append(row)
        by_base.setdefault(row[1], []).append(row)
        matrices[spec['name']] = m['confusion_matrix']
    _write_csv(os.path.join(out, 'table_classification.csv'), header, rows)
    atomic_write_json(os.path.join(out, 'confusion_matrices.json'), jsonable(matrices))

    mean_rows = []
    for base, group in by_base.items():
        columns = list(zip(*group))
        cells = [base, len(group)]
        for index in (3, 6, 7, 8, 9, 14):
            mean, std = _mean_std(list(columns[index]))
            cells.extend([mean, std])
        mean_rows.append(cells)
    _write_csv(os.path.join(out, 'table_classification_mean.csv'),
               ['base_name', 'n_seeds', 'accuracy_mean', 'accuracy_std', 'precision_mean',
                'precision_std', 'recall_mean', 'recall_std', 'f1_mean', 'f1_std', 'macro_f1_mean',
                'macro_f1_std', 'best_val_accuracy_mean', 'best_val_accuracy_std'], mean_rows)

    # McNemar against the baseline of the same seed
    lookup = {spec['name']: payload for spec, payload in finished}
    mc_rows = []
    for spec, payload in finished:
        suffix = spec['name'][len(spec.get('base_name', spec['name'])):]
        baseline = lookup.get(baseline_name + suffix)
        if baseline is None or baseline is payload:
            continue
        only_a, only_b, p = Evaluate_Metrics.mcnemar(
            payload['result']['true_y'], baseline['result']['pred_y'], payload['result']['pred_y'])
        mc_rows.append([spec['name'], baseline_name + suffix, only_a, only_b, '%.3g' % p])
    _write_csv(os.path.join(out, 'mcnemar_vs_baseline.csv'),
               ['variant', 'baseline', 'baseline_only_correct', 'variant_only_correct', 'p_value'],
               mc_rows)

    # accuracy per star rating
    ratings = sorted({rating for _, payload in finished for rating in payload['by_rating']})
    _write_csv(os.path.join(out, 'accuracy_by_rating.csv'), ['name'] + [str(r) for r in ratings],
               [[spec['name']] + [round(100 * payload['by_rating'][r][0], 1)
                                  if r in payload['by_rating'] else '' for r in ratings]
                for spec, payload in finished])

    # learning curves of the baseline units (first seed)
    units = {}
    for spec, payload in finished:
        base = spec.get('base_name', spec['name'])
        for unit in figure_units:
            if base == unit + '_last' and unit not in units:
                units[unit] = payload['result']
    if units:
        histories = {unit: result['history'] for unit, result in units.items()}
        best = {unit: result['best_epoch'] for unit, result in units.items()}
        order = [unit for unit in figure_units if unit in units]
        save_loss_and_accuracy(histories, out, 'fig_learning_curves_classification',
                               best_epochs=best, panel_order=order,
                               title='Text classification: loss and accuracy per epoch',
                               write_csv=False)
        write_epoch_summary(histories, best,
                            os.path.join(out, 'epoch_summary_classification.csv'),
                            max_epoch=max(result['config']['max_epoch'] for result in units.values()))


def _generation_reports(out, finished, figure_units):
    header = ['name', 'base_name', 'seed', 'val_perplexity', 'unigram_perplexity',
              'bigram_perplexity', 'next_word_accuracy_percent', 'majority_word_accuracy_percent',
              'params', 'best_epoch', 'epochs_run', 'time_per_epoch_s', 'n_samples',
              'mean_generated_tokens', 'finished_rate', 'empty_rate', 'exact_match_rate',
              'nearest_jaccard', 'nearest_lcs', 'val_jokes_nearest_lcs', 'random_nearest_lcs',
              'longest_copied_span', 'copied_3gram_rate', 'copied_8gram_rate', 'distinct_1',
              'distinct_2', 'repeat_bigram_rate', 'reference_f1', 'reference_lcs',
              'n_prompt_reference']
    rows, by_base = [], {}
    for spec, payload in finished:
        m, r, v = payload['metrics'], payload['result'], payload['result']['validation_metrics']
        row = [spec['name'], spec.get('base_name', spec['name']), spec['seed'],
               round(v['perplexity'], 1), round(v['unigram_perplexity'], 1),
               round(v['bigram_perplexity'], 1), round(100 * v['token_accuracy'], 2),
               round(100 * v['majority_word_accuracy'], 2), r['config']['trainable_parameters'],
               r['best_epoch'], r['n_epochs_run'], round(r['time_per_epoch'], 2), m['n_samples'],
               round(m['mean_generated_tokens'], 2), round(m['finished_rate'], 3),
               round(m['empty_rate'], 3), round(m['exact_match_rate'], 3),
               round(m['nearest_jaccard_mean'], 3), round(m['nearest_lcs_mean'], 3),
               round(m.get('validation_jokes_nearest_lcs', float('nan')), 3),
               round(m.get('random_words_nearest_lcs', float('nan')), 3),
               round(m['longest_copied_span_mean'], 2), round(m['copied_ngram_rate_3'], 3),
               round(m['copied_ngram_rate_8'], 3), round(m['distinct_1'], 3),
               round(m['distinct_2'], 3), round(m['repeat_bigram_rate'], 3),
               round(m['prompt_reference_f1'], 3), round(m['prompt_reference_lcs'], 3),
               m['n_prompt_reference']]
        rows.append(row)
        by_base.setdefault(row[1], []).append(row)
    _write_csv(os.path.join(out, 'table_generation.csv'), header, rows)

    mean_rows = []
    for base, group in by_base.items():
        columns = list(zip(*group))
        cells = [base, len(group)]
        for index in (3, 6, 24, 25):
            mean, std = _mean_std(list(columns[index]))
            cells.extend([mean, std])
        mean_rows.append(cells)
    _write_csv(os.path.join(out, 'table_generation_mean.csv'),
               ['base_name', 'n_seeds', 'perplexity_mean', 'perplexity_std', 'accuracy_mean',
                'accuracy_std', 'distinct1_mean', 'distinct1_std', 'distinct2_mean',
                'distinct2_std'], mean_rows)

    units = {}
    for spec, payload in finished:
        base = spec.get('base_name', spec['name'])
        if base in figure_units and base not in units:
            units[base] = payload
    if units:
        histories = {unit: payload['result']['history'] for unit, payload in units.items()}
        best = {unit: payload['result']['best_epoch'] for unit, payload in units.items()}
        order = [unit for unit in figure_units if unit in units]
        save_learning_curves(histories, out, 'fig_learning_curves_generation', 'train_loss',
                             'val_loss', 'next-word cross entropy', panel_order=order,
                             title='Text generation: loss per epoch', best_epochs=best,
                             write_csv=False)
        write_epoch_summary(histories, best, os.path.join(out, 'epoch_summary_generation.csv'),
                            max_epoch=max(p['result']['config']['max_epoch'] for p in units.values()))

        # the same prompts and seeds for every unit
        order = [unit for unit in figure_units if unit in units]
        first = units[order[0]]['table_samples']
        lines = ['| prompt | source | ' + ' | '.join(unit.upper() for unit in order) + ' |',
                 '|---|---|' + '---|' * len(order)]
        csv_rows = []
        for index, sample in enumerate(first):
            cells = [units[unit]['table_samples'][index]['text'].replace('|', '/') for unit in order]
            lines.append('| ' + sample['prompt'] + ' | ' + sample['prompt_source'] + ' | '
                         + ' | '.join(cells) + ' |')
            csv_rows.append([sample['prompt'], sample['prompt_source']] + cells)
        sampling = units[order[0]]['sampling_config']
        lines.append('\nSampling: ' + str(sampling) + '; same prompts and seeds for every unit.')
        atomic_write(os.path.join(out, 'samples_table.md'), lambda file: file.write('\n'.join(lines)),
                     mode='w')
        _write_csv(os.path.join(out, 'samples_table.csv'),
                   ['prompt', 'source'] + [unit.upper() for unit in order], csv_rows)


def _architecture(out, classification, generation):
    vocab_cls, vocab_gen = 30000, None
    if classification:
        vocab_cls = classification[0][1]['dataset_statistics']['vocab_size_with_special_tokens']
    if generation:
        vocab_gen = generation[0][1]['result']['config']['vocab_size']
    architecture_diagram(os.path.join(out, 'fig_architecture.png'),
                         classification_vocab=vocab_cls, generation_vocab=vocab_gen)
