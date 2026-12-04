'''
Drawing of the Stage 4 learning curves.

The per-epoch numbers recorded in the `history` dictionary of the two methods are written to a
CSV file (atomically, so a crash cannot leave a half written file) and drawn into one PNG per
figure.  Every figure has one panel per model and every panel shows the training curve and the
validation curve of the same quantity.

Changes with respect to the first version:

  * the validation curve is drawn as a real dashed line (no missing segments),
  * all panels of a figure share one y range (set `shared_y=False` to turn it off),
  * `best_epochs` draws a vertical line at the epoch whose weights are kept,
  * `save_loss_and_accuracy` draws loss and accuracy (the classifier is selected on validation
    accuracy) and stacks them into one figure,
  * `write_epoch_summary` writes the epochs run, the best epoch and the mean time per epoch of
    every model to one CSV, which is what Table 2 and Table 6 need,
  * `stack_figures` scales the figures to a common width before stacking.
'''

import csv
import os

from local_code.stage_4_code.Checkpoint import atomic_write
from local_code.stage_4_code.Plot_Figure import line_chart

TRAIN_COLOR, VALIDATION_COLOR = (31, 119, 180), (214, 39, 40)


def save_history_csv(history, csv_path):
    '''Write the per epoch numbers of one run to a CSV file'''
    keys = list(history.keys())
    length = max([len(history[key]) for key in keys] + [0])

    def writer(file):
        out = csv.writer(file)
        out.writerow(keys)
        for index in range(length):
            out.writerow([history[key][index] if index < len(history[key]) else ''
                          for key in keys])

    return atomic_write(csv_path, writer, mode='w')


def save_learning_curves(histories, output_folder, file_stem, train_key, val_key, y_label,
                         title=None, panel_order=None, y_min=None, y_max=None,
                         figure_size=(1260, 430), best_epochs=None, shared_y=True,
                         write_csv=True):
    '''
    Draw one panel per model.

    histories   : dict {model name: history dict}
    train_key   : history key of the training series ('train_loss', ...)
    val_key     : history key of the validation series ('val_loss', ...)
    best_epochs : optional dict {model name: kept epoch (1-based)}
    '''
    os.makedirs(output_folder, exist_ok=True)
    names = list(panel_order) if panel_order else list(histories.keys())
    panels = []
    for name in names:
        history = histories[name]
        vlines = []
        if best_epochs and best_epochs.get(name):
            vlines = [{'x': best_epochs[name], 'label': 'kept: epoch ' + str(best_epochs[name])}]
        panels.append({'title': name.upper() if len(name) <= 4 else name,
                       'y_label': y_label, 'y_min': y_min, 'y_max': y_max, 'vlines': vlines,
                       'series': [{'label': 'training', 'values': history[train_key],
                                   'color': TRAIN_COLOR},
                                  {'label': 'validation', 'values': history[val_key],
                                   'color': VALIDATION_COLOR, 'dashed': True}]})
        if write_csv:
            save_history_csv(history, os.path.join(output_folder,
                                                   file_stem + '_' + name + '_history.csv'))
    png_path = os.path.join(output_folder, file_stem + '.png')
    line_chart(panels, png_path, title=title, figure_size=figure_size, shared_y=shared_y)
    print('  figure saved to ' + png_path)
    return png_path


def stack_figures(paths, output_path, gap=32, background=(255, 255, 255)):
    '''Stack several PNG figures vertically (scaled to a common width) into one image'''
    from PIL import Image
    images = [Image.open(path).convert('RGB') for path in paths]
    width = max(image.width for image in images)
    resized = []
    for image in images:
        if image.width != width:
            image = image.resize((width, int(round(image.height * width / float(image.width)))),
                                 Image.LANCZOS)
        resized.append(image)
    height = sum(image.height for image in resized) + gap * (len(resized) - 1)
    canvas = Image.new('RGB', (width, height), background)
    y = 0
    for image in resized:
        canvas.paste(image, (0, y))
        y += image.height + gap
    folder = os.path.dirname(output_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    canvas.save(output_path)
    print('  combined figure saved to ' + output_path)
    return output_path


def save_loss_and_accuracy(histories, output_folder, file_stem, best_epochs=None,
                           title=None, panel_order=None, write_csv=True):
    '''Loss figure and accuracy figure, stacked into one image (classification)'''
    loss_png = save_learning_curves(histories, output_folder, file_stem + '_loss', 'train_loss',
                                    'val_loss', 'cross entropy loss', title=title,
                                    panel_order=panel_order, best_epochs=best_epochs,
                                    write_csv=write_csv)
    accuracy_png = save_learning_curves(histories, output_folder, file_stem + '_accuracy',
                                        'train_accuracy', 'val_accuracy', 'accuracy',
                                        panel_order=panel_order, best_epochs=best_epochs,
                                        write_csv=False)
    return stack_figures([loss_png, accuracy_png],
                         os.path.join(output_folder, file_stem + '_loss_and_accuracy.png'))


def write_epoch_summary(histories, best_epochs, csv_path, max_epoch=None):
    '''One row per model: epochs run, best epoch, stopped early or not, mean time per epoch'''
    def writer(file):
        out = csv.writer(file)
        out.writerow(['model', 'epochs_run', 'best_epoch', 'stopped_by', 'mean_epoch_seconds'])
        for name, history in histories.items():
            epochs = len(history['epoch'])
            times = [value for value in history.get('epoch_time', []) if value == value]
            stopped_by = ('early stopping' if (max_epoch is not None and epochs < max_epoch)
                          else 'epoch limit')
            out.writerow([name, epochs, (best_epochs or {}).get(name, ''), stopped_by,
                          round(sum(times) / len(times), 2) if times else ''])

    return atomic_write(csv_path, writer, mode='w')