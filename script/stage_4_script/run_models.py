'''
Runs every Stage 4 experiment.  This script only holds the experiment grid and the command
line; all the work is done by the modules in local_code/stage_4_code/.

USAGE
    python run_stage4.py                      run everything, resume what was interrupted
    python run_stage4.py --seeds 1 2 3        three seeds for every experiment
    python run_stage4.py --tasks generation   only one task
    python run_stage4.py --only gru_last gru_bidirectional
    python run_stage4.py --list               show the grid and what is finished
    python run_stage4.py --report-only        rebuild tables and figures from stored results
    python run_stage4.py --fresh              ignore stored results and checkpoints (start over)

IF THE COMPUTER SWITCHES OFF OR THE RUN IS STOPPED
    Run the same command again.  Finished experiments are skipped, an interrupted one continues
    from the checkpoint of its last finished epoch (at most one epoch of work is lost), and
    every file is written atomically so none can be left half written.  Ctrl+C (or SIGTERM)
    finishes the current epoch first and saves it; a second Ctrl+C stops at once.

WHERE THINGS GO   (default: <this folder>/result/stage_4_result/experiments)
    <task>/<name>/checkpoint.pt  result.pkl  metrics.json  history.csv  samples.json
    status.json  run.log  report/    (tables, figures, sample jokes)

Do not combine --epochs with an output folder that holds real results: use --output.
'''

import argparse
import os
import sys
import time
from pathlib import Path

SCRIPT_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_FOLDER.parents[1]
DATA_ROOT = PROJECT_ROOT / 'data' / 'stage_4_data'
DEFAULT_CLASSIFICATION_DATA = Path(os.environ.get(
    'STAGE4_CLASSIFICATION_PATH', DATA_ROOT / 'text_classification'))
DEFAULT_GENERATION_DATA = Path(os.environ.get(
    'STAGE4_GENERATION_PATH', DATA_ROOT / 'text_generation'))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_code.stage_4_code.Checkpoint import (STOP, TrainingInterrupted, read_status,
                                                start_logging)

DEFAULT_OUTPUT = SCRIPT_FOLDER / 'result' / 'stage_4_result' / 'experiments'
NO_STOPWORDS = {'remove_stopwords': True, 'remove_punctuation': True}


# ----------------------------------------------------------------------------------------
# the experiment grid
# ----------------------------------------------------------------------------------------
# (base name, recurrent unit, method class attributes that differ from the baseline, loader options)
CLASSIFICATION_BASELINES = [
    ('rnn_last', 'rnn', {}, {}),
    ('gru_last', 'gru', {}, {}),
    ('lstm_last', 'lstm', {}, {}),
]
CLASSIFICATION_ABLATIONS = [
    ('gru_bidirectional', 'gru', {'bidirectional': True}, {}),
    ('lstm_2layers', 'lstm', {'num_layers': 2}, {}),
    ('gru_mean', 'gru', {'pooling': 'mean'}, {}),
    ('gru_max', 'gru', {'pooling': 'max'}, {}),
    ('rnn_mean', 'rnn', {'pooling': 'mean'}, {}),
    ('gru_nostop', 'gru', {}, NO_STOPWORDS),
]
GENERATION_BASELINES = [
    ('rnn', 'rnn', {}, {}),
    ('gru', 'gru', {}, {}),
    ('lstm', 'lstm', {}, {}),
]
GENERATION_ABLATIONS = [
    ('lstm_2layers', 'lstm', {'num_layers': 2}, {}),
    ('gru_2layers', 'gru', {'num_layers': 2}, {}),
]


def build_grid(seeds, tasks, only, epochs):
    '''List of experiment specs, baselines first so that the main tables fill up early'''
    tiers = []
    if 'classification' in tasks:
        tiers.append(('classification', CLASSIFICATION_BASELINES))
    if 'generation' in tasks:
        tiers.append(('generation', GENERATION_BASELINES))
    if 'classification' in tasks:
        tiers.append(('classification', CLASSIFICATION_ABLATIONS))
    if 'generation' in tasks:
        tiers.append(('generation', GENERATION_ABLATIONS))

    specs = []
    for task, entries in tiers:
        for base, unit, overrides, data_options in entries:
            if only and base not in only and (task + '/' + base) not in only:
                continue
            for seed in seeds:
                overrides_run = dict(overrides)
                if epochs:
                    overrides_run['max_epoch'] = int(epochs)
                suffix = '_s' + str(seed) if len(seeds) > 1 else ''
                specs.append({'task': task, 'name': base + suffix, 'base_name': base,
                              'rnn_type': unit, 'seed': int(seed), 'overrides': overrides_run,
                              'data_options': dict(data_options)})
    return specs


# ----------------------------------------------------------------------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(description='Run all Stage 4 experiments (resumable).')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT), help='folder for all results')
    parser.add_argument('--tasks', nargs='+', default=['classification', 'generation'],
                        choices=['classification', 'generation'])
    parser.add_argument('--only', nargs='+', default=None,
                        help='run only these experiments (base name, or task/base name)')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1])
    parser.add_argument('--device', default=None, help='cpu, cuda, cuda:0 ... (default: automatic)')
    parser.add_argument('--classification-data', default=str(DEFAULT_CLASSIFICATION_DATA),
                        help='IMDb folder (default: <project>/data/stage_4_data/text_classification)')
    parser.add_argument('--generation-data', default=str(DEFAULT_GENERATION_DATA),
                        help='folder that holds the joke file (default: <project>/data/stage_4_data/text_generation)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='override max_epoch (smoke tests; use a separate --output)')
    parser.add_argument('--fresh', action='store_true', help='ignore results and checkpoints')
    parser.add_argument('--list', action='store_true', help='show the grid and its status, then exit')
    parser.add_argument('--report-only', action='store_true',
                        help='only rebuild the tables and figures')
    parser.add_argument('--stop-on-error', action='store_true',
                        help='stop at the first failed experiment (default: continue)')
    # sampling of the generated jokes (identical for every unit)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--max-new-tokens', type=int, default=40)
    parser.add_argument('--n-eval-prompts', type=int, default=100)
    parser.add_argument('--sample-seed', type=int, default=1000)
    return parser.parse_args()


def print_grid(specs, status):
    print('%-16s %-26s %s' % ('task', 'name', 'status'))
    for spec in specs:
        entry = status.get(spec['task'] + '/' + spec['name'], {})
        print('%-16s %-26s %s' % (spec['task'], spec['name'], entry.get('state', 'pending')))


def rebuild_report(output, specs):
    try:
        from local_code.stage_4_code.Report_Builder import build_reports
        folder = build_reports(output, specs)
        print('report written to ' + folder)
    except Exception as error:
        print('report could not be built: ' + repr(error))


def main():
    arguments = parse_arguments()
    output = os.path.abspath(arguments.output)
    os.makedirs(output, exist_ok=True)
    start_logging(os.path.join(output, 'run.log'))
    STOP.install()

    specs = build_grid(arguments.seeds, arguments.tasks, arguments.only, arguments.epochs)
    status_path = os.path.join(output, 'status.json')
    print('output folder: ' + output)
    print(str(len(specs)) + ' experiments in the grid')

    if arguments.list:
        print_grid(specs, read_status(status_path))
        return 0
    if arguments.report_only:
        rebuild_report(output, specs)
        return 0

    from local_code.stage_4_code.Experiment_Runner import run_experiment
    data_paths = {'classification': arguments.classification_data,
                  'generation': arguments.generation_data}
    generation_settings = {'temperature': arguments.temperature, 'top_k': arguments.top_k,
                           'max_new_tokens': arguments.max_new_tokens,
                           'n_eval_prompts': arguments.n_eval_prompts,
                           'sample_seed': arguments.sample_seed}

    failures, started = [], time.time()
    exit_code = 0
    try:
        for index, spec in enumerate(specs, start=1):
            print('\n[' + str(index) + '/' + str(len(specs)) + '] ' + spec['task'] + '/' + spec['name'])
            try:
                run_experiment(spec, output, data_paths=data_paths, device=arguments.device,
                               fresh=arguments.fresh, generation_settings=generation_settings)
            except (TrainingInterrupted, KeyboardInterrupt):
                raise
            except Exception:
                failures.append(spec['task'] + '/' + spec['name'])
                if arguments.stop_on_error:
                    raise
            if STOP.requested:
                raise TrainingInterrupted(STOP.reason)
    except (TrainingInterrupted, KeyboardInterrupt):
        print('\nStopped.  Everything finished so far is saved.  Run the same command again '
              'to continue where it stopped.')
        exit_code = 130
    finally:
        rebuild_report(output, specs)

    if failures:
        print('\nfailed experiments: ' + ', '.join(failures) + ' (see run.log; run again to retry)')
        exit_code = exit_code or 1
    print('total time this session: ' + str(round((time.time() - started) / 60.0, 1)) + ' min')
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
