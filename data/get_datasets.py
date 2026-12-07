import os
import pickle
from copy import deepcopy

from config import osr_split_dir
from data.data_utils import MergedDataset
from data.cub import get_cub_datasets
from data.fgvc_aircraft import get_aircraft_datasets
from data.stanford_cars import get_scars_datasets


get_dataset_funcs = {
    'cub': get_cub_datasets,
    'aircraft': get_aircraft_datasets,
    'scars': get_scars_datasets,
}

ssb_split_files = {
    'cub': 'cub_osr_splits.pkl',
    'aircraft': 'aircraft_osr_splits.pkl',
    'scars': 'scars_osr_splits.pkl',
}


def get_datasets(dataset_name, train_transform, test_transform, args):

    """
    :return: train_dataset: MergedDataset which concatenates labelled and unlabelled
             test_dataset,
             unlabelled_train_examples_test,
             datasets
    """

    if dataset_name not in get_dataset_funcs.keys():
        raise ValueError(f'Unsupported dataset: {dataset_name}')

    # Get datasets
    get_dataset_f = get_dataset_funcs[dataset_name]
    datasets = get_dataset_f(train_transform=train_transform, test_transform=test_transform,
                            train_classes=args.train_classes,
                            prop_train_labels=args.prop_train_labels,
                            split_train_val=False)

    # Set target transforms:
    target_transform_dict = {}
    for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes)):
        target_transform_dict[cls] = i
    target_transform = lambda x: target_transform_dict[x]

    for dataset_name, dataset in datasets.items():
        if dataset is not None:
            dataset.target_transform = target_transform

    # Train split (labelled and unlabelled classes) for training
    train_dataset = MergedDataset(labelled_dataset=deepcopy(datasets['train_labelled']),
                                  unlabelled_dataset=deepcopy(datasets['train_unlabelled']))

    test_dataset = datasets['test']
    unlabelled_train_examples_test = deepcopy(datasets['train_unlabelled'])
    unlabelled_train_examples_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets


def get_class_splits(args):
    """Set `args.train_classes` (Old) and `args.unlabeled_classes` (New) from the SSB splits."""

    if args.dataset_name not in ssb_split_files:
        raise NotImplementedError(f'Unsupported dataset: {args.dataset_name}')

    args.image_size = 224
    split_path = os.path.join(osr_split_dir, ssb_split_files[args.dataset_name])
    with open(split_path, 'rb') as handle:
        class_info = pickle.load(handle)

    args.train_classes = class_info['known_classes']
    open_set_classes = class_info['unknown_classes']
    args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

    return args
