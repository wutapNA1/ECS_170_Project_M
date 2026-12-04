'''
Runs ONE Stage 4 experiment end to end and stores everything it produces.

An experiment is a small dictionary (see run_stage4.py):

    {'task': 'classification' | 'generation', 'name': 'gru_bidirectional', 'base_name': ...,
     'rnn_type': 'gru', 'seed': 1, 'overrides': {...method class attributes...},
     'data_options': {...loader class attributes...}}

Files written to  <root>/<task>/<name>/ :

    checkpoint.pt (+ .bak)  after every epoch, deleted never; lets an interrupted run resume
    result.pkl    (+ .bak)  the complete result: predictions / samples, history, metrics, config
    metrics.json            the numbers of the tables, human readable
    history.csv             the per epoch curves
    samples.json            (generation) the generated jokes

and the manifest <root>/status.json  (pending / running / interrupted / failed / done).

Resume rules: an experiment whose result.pkl exists is skipped (unless fresh=True); an
experiment with a checkpoint continues from the last finished epoch; every file is written
atomically.  If the computer switches off, re-run the same command.
'''

import os
import time
import traceback

import numpy as np

from local_code.stage_4_code.Checkpoint import (TrainingInterrupted, atomic_write_json,
                                                atomic_write_pickle, load_with_backup,
                                                update_status)
from local_code.stage_4_code.Dataset_Loader_Classification import Dataset_Loader_Classification
from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Evaluate_Generation import Evaluate_Generation
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation
from local_code.stage_4_code.Method_RNN import Method_RNN
from local_code.stage_4_code.Plot_Learning_Curve import save_history_csv

import pickle

_DATA = {}


# ----------------------------------------------------------------------------------------
# paths and status
# ----------------------------------------------------------------------------------------
def experiment_paths(root, task, name):
    folder = os.path.join(root, task, name)
    return {'folder': folder,
            'checkpoint': os.path.join(folder, 'checkpoint.pt'),
            'result': os.path.join(folder, 'result.pkl'),
            'metrics': os.path.join(folder, 'metrics.json'),
            'history': os.path.join(folder, 'history.csv'),
            'samples': os.path.join(folder, 'samples.json'),
            'status': os.path.join(root, 'status.json')}


def load_result(root, task, name):
    '''The stored payload of a finished experiment, or None'''
    path = experiment_paths(root, task, name)['result']
    return load_with_backup(path, lambda file: pickle.load(file))


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


# ----------------------------------------------------------------------------------------
# data (loaded once per cleaning option set, shared by all experiments of a process)
# ----------------------------------------------------------------------------------------
def load_classification_data(options=None, data_path=None):
    options = dict(options or {})
    key = ('classification', tuple(sorted(options.items())), data_path)
    if key not in _DATA:
        attributes = dict(options)
        if data_path:
            attributes['dataset_source_folder_path'] = data_path
        loader = type('Loader_Classification', (Dataset_Loader_Classification,), attributes)()
        loader.load()
        loader.print_dataset_information()
        _DATA[key] = (loader, loader.get_splits())
    return _DATA[key]


def load_generation_data(options=None, data_path=None):
    options = dict(options or {})
    key = ('generation', tuple(sorted(options.items())), data_path)
    if key not in _DATA:
        attributes = dict(options)
        if data_path:
            attributes['dataset_source_folder_path'] = data_path
        loader = type('Loader_Generation', (Dataset_Loader_Generation,), attributes)()
        loader.load()
        loader.print_dataset_information()
        _DATA[key] = (loader, {'train': loader.data['train'], 'validation': loader.data['validation'],
                               'vocabulary': loader.vocabulary})
    return _DATA[key]


# ----------------------------------------------------------------------------------------
# one experiment
# ----------------------------------------------------------------------------------------
def _prepare(spec, root, fresh):
    paths = experiment_paths(root, spec['task'], spec['name'])
    key = spec['task'] + '/' + spec['name']
    if fresh:
        for name in ('checkpoint', 'result'):
            for suffix in ('', '.bak', '.tmp'):
                if os.path.exists(paths[name] + suffix):
                    os.remove(paths[name] + suffix)
    return paths, key


def run_experiment(spec, root, data_paths=None, device=None, fresh=False, generation_settings=None):
    '''Run (or resume, or skip) one experiment; returns its stored payload'''
    paths, key = _prepare(spec, root, fresh)
    if not fresh:
        existing = load_result(root, spec['task'], spec['name'])
        if existing is not None:
            print('[skip] ' + key + ' is finished (result file found)')
            update_status(paths['status'], key, state='done')
            return existing

    resuming = os.path.exists(paths['checkpoint']) or os.path.exists(paths['checkpoint'] + '.bak')
    print('\n==== ' + key + (' (resuming from a checkpoint)' if resuming else '') + ' ====')
    update_status(paths['status'], key, state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'))
    try:
        if spec['task'] == 'classification':
            payload = _run_classification(spec, paths, (data_paths or {}).get('classification'),
                                          device)
        elif spec['task'] == 'generation':
            payload = _run_generation(spec, paths, (data_paths or {}).get('generation'), device,
                                      generation_settings or {})
        else:
            raise ValueError('unknown task: ' + str(spec['task']))
    except TrainingInterrupted:
        update_status(paths['status'], key, state='interrupted')
        print('[interrupted] ' + key + ': the checkpoint of the last finished epoch is saved')
        raise
    except Exception as error:
        update_status(paths['status'], key, state='failed', error=repr(error))
        print('[failed] ' + key + ': ' + repr(error))
        traceback.print_exc()
        raise
    update_status(paths['status'], key, state='done')
    return payload


def _build_method(method_class, spec, vocab_size, paths, device):
    attributes = dict(spec.get('overrides', {}))
    attributes['rnn_type'] = spec['rnn_type']
    attributes['seed'] = spec['seed']
    model = type('Method_' + spec['name'], (method_class,), attributes)(vocab_size=vocab_size)
    model.checkpoint_path = paths['checkpoint']
    model.device = device
    return model


def _run_classification(spec, paths, data_path, device):
    loader, splits = load_classification_data(spec.get('data_options'), data_path)
    model = _build_method(Method_RNN, spec, len(splits['vocabulary']), paths, device)
    model.data = {'train': splits['train'], 'validation': splits['validation'],
                  'test': splits['test'], 'vocabulary': splits['vocabulary']}
    result = model.run()

    evaluator = Evaluate_Metrics('metrics', 'binary sentiment metrics')
    evaluator.data = {'true_y': result['true_y'], 'pred_y': result['pred_y']}
    metrics = evaluator.evaluate()
    evaluator.print_metrics(metrics, title=spec['name'])
    by_rating = Evaluate_Metrics.accuracy_by_rating(result['true_y'], result['pred_y'],
                                                    splits['test']['rating'])
    payload = {'spec': spec, 'result': result, 'metrics': metrics, 'by_rating': by_rating,
               'dataset_statistics': loader.statistics, 'finished_at': time.time()}

    atomic_write_pickle(paths['result'], payload)
    save_history_csv(result['history'], paths['history'])
    atomic_write_json(paths['metrics'], jsonable({
        'name': spec['name'], 'config': result['config'], 'metrics': metrics,
        'accuracy_by_rating': {str(k): v for k, v in by_rating.items()},
        'test_loss': result['test_loss'], 'best_epoch': result['best_epoch'],
        'best_val_accuracy': result['best_val_accuracy'], 'n_epochs_run': result['n_epochs_run'],
        'training_time': result['training_time'], 'time_per_epoch': result['time_per_epoch'],
        'dataset_statistics': loader.statistics}))
    return payload


_CONTROL_DONE = []


def _run_generation(spec, paths, data_path, device, settings):
    loader, splits = load_generation_data(spec.get('data_options'), data_path)
    model = _build_method(Method_RNN_Generation, spec, len(splits['vocabulary']), paths, device)
    model.data = {'train': splits['train'], 'validation': splits['validation'],
                  'test': splits['validation'], 'vocabulary': splits['vocabulary']}
    result = model.run()

    n_eval = int(settings.get('n_eval_prompts', 100))
    sample_seed = int(settings.get('sample_seed', 1000))
    sampling = {key: settings[key] for key in ('temperature', 'top_k', 'repetition_penalty',
                                               'max_new_tokens') if key in settings}
    eval_prompts = loader.evaluation_prompts(n_eval)
    table_prompts = (loader.prompt_examples + loader.train_prompt_examples[:3]
                     + list(loader.invented_prompts))
    eval_samples = model.generate_batch(eval_prompts, seed=sample_seed, **sampling)
    table_samples = model.generate_batch(table_prompts, seed=sample_seed + 5000, **sampling)
    table_kinds = (['validation'] * len(loader.prompt_examples)
                   + ['training'] * len(loader.train_prompt_examples[:3])
                   + ['invented'] * len(loader.invented_prompts))
    for sample, kind in zip(table_samples, table_kinds):
        sample['prompt_source'] = kind

    config = model.sampling_config(**sampling)
    evaluator = Evaluate_Generation('generation', 'joke generation metrics')
    evaluator.data = {'samples': eval_samples, 'train_texts': splits['train']['text'],
                      'validation_texts': splits['validation']['text'],
                      'validation_metrics': result['validation_metrics'],
                      'max_new_tokens': config['max_new_tokens'], 'seed': sample_seed}
    metrics = evaluator.evaluate()
    evaluator.print_metrics(metrics, title=spec['name'])

    if not _CONTROL_DONE:
        control = evaluator.positive_control(splits['train']['text'])
        keys = ('exact_match_rate', 'nearest_jaccard_mean', 'nearest_lcs_mean',
                'copied_ngram_rate_3', 'copied_ngram_rate_8', 'longest_copied_span_mean')
        atomic_write_json(os.path.join(os.path.dirname(paths['folder']), 'positive_control.json'),
                          jsonable({key: control[key] for key in keys}))
        print('positive control (every value should be 1.0, the span is a length): '
              + str({key: round(control[key], 3) for key in keys}))
        _CONTROL_DONE.append(True)

    payload = {'spec': spec, 'result': result, 'metrics': metrics,
               'eval_samples': eval_samples, 'table_samples': table_samples,
               'sampling_config': config, 'dataset_statistics': loader.statistics,
               'finished_at': time.time()}
    atomic_write_pickle(paths['result'], payload)
    save_history_csv(result['history'], paths['history'])
    atomic_write_json(paths['samples'], jsonable({'sampling': config, 'table': table_samples,
                                                  'evaluation': eval_samples}))
    atomic_write_json(paths['metrics'], jsonable({
        'name': spec['name'], 'config': result['config'], 'metrics': metrics,
        'validation_metrics': result['validation_metrics'], 'best_epoch': result['best_epoch'],
        'n_epochs_run': result['n_epochs_run'], 'training_time': result['training_time'],
        'time_per_epoch': result['time_per_epoch'], 'dataset_statistics': loader.statistics}))
    return payload