"""Abstract class defining the required interface for Sup3r model subclasses"""

import copy
import logging
import os
import pprint
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from warnings import warn

import numpy as np
import pandas as pd
import tensorflow as tf
from gaps.config import load_config
from phygnn import CustomNetwork
from tensorflow.keras import optimizers

import sup3r.utilities.loss_metrics
from sup3r.preprocessing.data_handlers import ExoData
from sup3r.preprocessing.utilities import numpy_if_tensor
from sup3r.utilities import VERSION_RECORD
from sup3r.utilities.utilities import Timer, camel_to_underscore, safe_cast

from .utilities import SUP3R_LAYERS, TensorboardMixIn

logger = logging.getLogger(__name__)


class AbstractSingleModel(ABC, TensorboardMixIn):
    """
    Abstract class to define the required training interface for Sup3r model
    subclasses
    """

    def __init__(self):
        super().__init__()
        self.gpu_list = tf.config.list_physical_devices('GPU')
        self.default_device = '/gpu:0' if len(self.gpu_list) > 0 else '/cpu:0'
        self.timer = Timer()
        self.name = None
        self.loss_name = None
        self._strategy = None
        self._multi_gpu = False
        self._loss_fun = None
        self._version_record = VERSION_RECORD
        self._meta = None
        self._history = None
        self._optimizer = None
        self._gen = None
        self._means = None
        self._stdevs = None
        self._train_record = pd.DataFrame()
        self._val_record = pd.DataFrame()

    def load_network(self, model, name):
        """Load a CustomNetwork object from hidden layers config, .json file
        config, or .pkl file saved pre-trained model.

        Parameters
        ----------
        model : str | dict
            Model hidden layers config, a .json with "hidden_layers" key, or a
            .pkl for a saved pre-trained model.
        name : str
            Name of the model to be loaded

        Returns
        -------
        model : phygnn.CustomNetwork
            CustomNetwork object initialized from the model input.
        """

        if isinstance(model, str):
            model = self._load_model_from_string(model, name)

        if isinstance(model, list):
            with self._training_scope():
                model = CustomNetwork(hidden_layers=model, name=name)

        if not isinstance(model, CustomNetwork):
            msg = (
                'Something went wrong. Tried to load a custom network '
                'but ended up with a model of type "{}"'.format(type(model))
            )
            logger.error(msg)
            raise TypeError(msg)

        return model

    def _load_model_from_string(self, model, name):
        """Load a CustomNetwork object from a config or a .pkl file"""
        if model.endswith('.pkl'):
            with self._training_scope(self.default_device):
                return CustomNetwork.load(model)

        model = load_config(model)
        self._meta[f'config_{name}'] = model
        if 'hidden_layers' in model:
            return model['hidden_layers']

        if (
            'meta' in model
            and f'config_{name}' in model['meta']
            and 'hidden_layers' in model['meta'][f'config_{name}']
        ):
            return model['meta'][f'config_{name}']['hidden_layers']

        msg = (
            'Could not load model from json config, need "hidden_layers" key '
            f'or "meta/config_{name}/hidden_layers" at top level but only '
            f'found: {model.keys()}'
        )
        logger.error(msg)
        raise KeyError(msg)

    @property
    def strategy(self):
        """Optional TensorFlow distribution strategy."""
        return self._strategy

    def configure_multi_gpu(self, multi_gpu=False):
        """Configure optional multi-GPU training through MirroredStrategy.

        Parameters
        ----------
        multi_gpu : bool
            Flag to create a MirroredStrategy automatically when multiple GPUs
            are available.
        """

        self._multi_gpu = bool(multi_gpu)
        if self._strategy is not None or not multi_gpu:
            return self._strategy

        if len(self.gpu_list) > 1:
            devices = [f'/gpu:{i}' for i in range(len(self.gpu_list))]
            self._strategy = tf.distribute.MirroredStrategy(devices=devices)
        else:
            self._strategy = None

        if self._strategy is not None:
            logger.info(
                'Configured distribution strategy "%s" with %s replicas.',
                self._strategy.__class__.__name__,
                self._strategy.num_replicas_in_sync,
            )
        elif multi_gpu:
            logger.warning(
                'multi_gpu=True was requested but fewer than two GPUs are '
                'available. Falling back to non-strategy execution.'
            )

    def _training_scope(self, device=None):
        """Get a strategy scope or a concrete device context."""
        if tf.distribute.get_replica_context() is not None:
            return nullcontext()

        if self.strategy is not None:
            return self.strategy.scope()
        if device is not None:
            return tf.device(device)
        return nullcontext()

    @property
    def means(self):
        """Get the data normalization mean values.

        Returns
        -------
        np.ndarray
        """
        return self._means

    @property
    def stdevs(self):
        """Get the data normalization standard deviation values.

        Returns
        -------
        np.ndarray
        """
        return self._stdevs

    def set_norm_stats(self, new_means, new_stdevs):
        """Set the normalization statistics associated with a data batch
        handler to model attributes.

        Parameters
        ----------
        new_means : dict | None
            Set of mean values for data normalization keyed by feature name.
            Can be used to maintain a consistent normalization scheme between
            transfer learning domains.
        new_stdevs : dict | None
            Set of stdev values for data normalization keyed by feature name.
            Can be used to maintain a consistent normalization scheme between
            transfer learning domains.
        """

        if new_means is not None and new_stdevs is not None:
            logger.info('Setting new normalization statistics...')
            logger.debug(
                "Model's previous data mean values:\n%s",
                pprint.pformat(self._means, indent=2),
            )
            logger.debug(
                "Model's previous data stdev values:\n%s",
                pprint.pformat(self._stdevs, indent=2),
            )

            self._means = {k: np.float32(v) for k, v in new_means.items()}
            self._stdevs = {k: np.float32(v) for k, v in new_stdevs.items()}

            if not isinstance(self._means, dict) or not isinstance(
                self._stdevs, dict
            ):
                msg = (
                    'Means and stdevs need to be dictionaries with keys as '
                    'feature names but received means of type '
                    f'{type(self._means)} and '
                    f'stdevs of type {type(self._stdevs)}'
                )
                logger.error(msg)
                raise TypeError(msg)

            missing = [f for f in self.lr_features if f not in self._means]
            missing += [
                f for f in self.hr_exo_features if f not in self._means
            ]
            missing += [
                f for f in self.hr_out_features if f not in self._means
            ]
            if missing:
                msg = (
                    f'Need means for features "{missing}" but did not find '
                    f'in new means array: {self._means}'
                )

            logger.debug(
                'Set data normalization mean values:\n%s',
                pprint.pformat(self._means, indent=2),
            )
            logger.debug(
                'Set data normalization stdev values:\n%s',
                pprint.pformat(self._stdevs, indent=2),
            )

    def norm_input(self, low_res):
        """Normalize low resolution data being input to the generator.

        Parameters
        ----------
        low_res : np.ndarray
            Un-normalized low-resolution input data in physical units, usually
            a 4D or 5D array of shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)

        Returns
        -------
        low_res : np.ndarray
            Normalized low-resolution input data, usually a 4D or 5D array of
            shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)
        """
        if self._means is not None:
            if isinstance(low_res, tf.Tensor):
                low_res = low_res.numpy()

            missing = [fn for fn in self.lr_features if fn not in self._means]
            if missing:
                msg = (
                    f'Could not find low-res input features {missing} in '
                    f'means/stdevs: {self._means}/{self._stdevs}'
                )
                logger.error(msg)
                raise KeyError(msg)

            means = np.array([self._means[fn] for fn in self.lr_features])
            stdevs = np.array([self._stdevs[fn] for fn in self.lr_features])
            if any(stdevs == 0):
                stdevs = np.where(stdevs == 0, 1, stdevs)
                msg = 'Some standard deviations are zero.'
                logger.warning(msg)
                warn(msg)
            low_res = (low_res.copy() - means) / stdevs

        return low_res

    def un_norm_output(self, output):
        """Un-normalize synthetically generated output data to physical units

        Parameters
        ----------
        output : tf.Tensor | np.ndarray
            Synthetically generated high-resolution data

        Returns
        -------
        output : np.ndarray
            Synthetically generated high-resolution data
        """
        if self._means is not None:
            if isinstance(output, tf.Tensor):
                output = output.numpy()

            missing = [
                fn for fn in self.hr_out_features if fn not in self._means
            ]
            if missing:
                msg = (
                    f'Could not find high-res output features {missing} in '
                    f'means/stdevs: {self._means}/{self._stdevs}'
                )
                logger.error(msg)
                raise KeyError(msg)

            means = [self._means[fn] for fn in self.hr_out_features]
            stdevs = [self._stdevs[fn] for fn in self.hr_out_features]
            means = np.array(means)
            stdevs = np.array(stdevs)

            output = (output * stdevs) + means

        return output

    @property
    def optimizer(self):
        """Get the tensorflow optimizer to perform gradient descent
        calculations for the generative network.

        Returns
        -------
        tf.keras.optimizers.Optimizer
        """
        if self._optimizer is None:
            with self._training_scope():
                self._optimizer = self.init_optimizer(
                    self._optimizer_config, learning_rate=None
                )
        return self._optimizer

    def update_optimizer_gen(self, **kwargs):
        """Update optimizer by changing current configuration

        Parameters
        ----------
        kwargs : dict
            kwargs to use for optimizer configuration update
        """
        conf = self._optimizer_config.copy()
        conf.update(**kwargs)
        self._optimizer_config = conf
        if self._optimizer is not None:
            opt_conf = conf.copy()
            opt_conf.pop('class_name', None)
            self._optimizer = self._optimizer.__class__.from_config(opt_conf)

    @property
    def history(self):
        """
        Model training history DataFrame (None if not yet trained)

        Returns
        -------
        pandas.DataFrame | None
        """
        if self._history is None:
            self._history = pd.DataFrame(columns=['elapsed_time'])
            self._history.index.name = 'epoch'
        return self._history

    @property
    def generator(self):
        """Get the generative model.

        Returns
        -------
        phygnn.base.CustomNetwork
        """
        return self._gen

    @property
    def generator_weights(self):
        """Get a list of layer weights and bias terms for the generator model.

        Returns
        -------
        list
        """
        return self.generator.weights

    def _init_generator_weights(self, lr_shape, hr_shape, device=None):
        """Initialize generator weights with a dummy forward pass.

        Parameters
        ----------
        lr_shape : tuple
            Shape of one batch of low resolution input data. The batch size
            axis must be included, but the exact batch size does not matter.
        hr_shape : tuple
            Shape of one batch of high resolution output data. The batch size
            axis must be included, but the exact batch size does not matter.
        device : str | None
            Option to place model weights on a device. If None,
            self.default_device will be used.
        """

        if self.generator_weights:
            return

        if device is None:
            device = self.default_device

        logger.info('Initializing generator weights on device "%s"', device)
        low_res = tf.cast(np.ones(lr_shape), dtype=tf.float32)
        hi_res_exo = {}

        if self.hr_exo_features:
            exo_shape = (*hr_shape[:-1], 1)
            dense_exo = tf.cast(np.ones(exo_shape), dtype=tf.float32)
            sparse_exo = np.full(exo_shape, np.nan, dtype=np.float32)
            sparse_exo.reshape(-1)[::10] = 1
            sparse_exo = tf.convert_to_tensor(sparse_exo)
            hi_res_exo = {
                feature: sparse_exo if feature.endswith('obs') else dense_exo
                for feature in self.hr_exo_features
            }
        with self._training_scope(device):
            out = self._tf_generate(low_res, hi_res_exo)

        msg = (
            f'Number of model outputs {out.shape[-1]} does not '
            'match the number of computed hr_out_features '
            f'{len(self.hr_out_features)}'
        )
        assert out.shape[-1] == len(self.hr_out_features), msg

    @staticmethod
    def init_optimizer(optimizer, learning_rate):
        """Initialize keras optimizer object.

        Parameters
        ----------
        optimizer : tf.keras.optimizers.Optimizer | dict | None | str
            Instantiated tf.keras.optimizers object or a dict optimizer config
            from tf.keras.optimizers.get_config(). None defaults to Adam.
        learning_rate : float, optional
            Optimizer learning rate. Not used if optimizer input arg is a
            pre-initialized object or if optimizer input arg is a config dict.

        Returns
        -------
        optimizer : tf.keras.optimizers.Optimizer
            Initialized optimizer object.
        """
        if isinstance(optimizer, dict):
            optimizer = optimizer.copy()
            class_name = optimizer.pop('class_name', None)
            if class_name is None:
                class_name = optimizer['name']
            optimizer = optimizers.deserialize({
                'class_name': class_name,
                'config': optimizer,
            })
        elif optimizer is None:
            optimizer = optimizers.Adam(learning_rate=learning_rate)

        return optimizer

    @classmethod
    def get_optimizer_init_config(cls, optimizer, learning_rate):
        """Get a serializable optimizer config from init inputs."""
        if isinstance(optimizer, dict):
            conf = optimizer.copy()
        else:
            conf = cls.get_optimizer_config(
                cls.init_optimizer(optimizer, learning_rate)
            )
        for key, value in conf.items():
            if np.issubdtype(type(value), np.floating):
                conf[key] = float(value)
            elif np.issubdtype(type(value), np.integer):
                conf[key] = int(value)
        return conf

    @staticmethod
    def load_saved_params(out_dir, verbose=True):
        """Load saved model_params (you need this and the gen+disc models
        to load a full model).

        Parameters
        ----------
        out_dir : str
            Directory to load model files from.
        verbose : bool
            Flag to log information about the loaded model.

        Returns
        -------
        params : dict
            Model parameters loaded from disk json file. This should be the
            same as self.model_params with and additional 'history' entry.
            Should be all the kwargs you need to init a model.
        """

        fp_params = os.path.join(out_dir, 'model_params.json')
        params = load_config(fp_params)

        # using the saved model dir makes this more portable
        fp_history = os.path.join(out_dir, 'history.csv')
        if os.path.exists(fp_history):
            params['history'] = fp_history
        else:
            params['history'] = None

        if 'version_record' in params:
            version_record = params.pop('version_record')
            if verbose:
                logger.debug(
                    'Loading model from disk that was created with the '
                    'following package versions: \n%s',
                    pprint.pformat(version_record, indent=2),
                )

        means = params.get('means', None)
        stdevs = params.get('stdevs', None)
        if means is not None and stdevs is not None:
            means = {k: np.float32(v) for k, v in means.items()}
            stdevs = {k: np.float32(v) for k, v in stdevs.items()}
            params['means'] = means
            params['stdevs'] = stdevs

        return params

    def _init_records(self):
        """Initialize running records used to compute loss details running
        means"""
        if self._history is not None:
            train_cols = [c for c in self._history.columns if 'train_' in c]
            val_cols = [c for c in self._history.columns if 'val_' in c]
            self._train_record = self._history[train_cols].iloc[-1:]
            self._train_record = self._train_record.reset_index(drop=True)
            self._val_record = self._history[val_cols].iloc[-1:]
            self._val_record = self._val_record.reset_index(drop=True)

    @tf.function
    def get_hr_exo_input(self, hi_res):
        """Get exogenous feature data from hi_res

        Parameters
        ----------
        hi_res : tf.Tensor
            Ground truth high resolution spatiotemporal data.

        Returns
        -------
        exo_data : dict
            Dictionary of exogenous feature data used as input to tf_generate.
            e.g. ``{'topography': tf.Tensor(...)}``
        """
        if len(self.hr_exo_features) == 0:
            return {}
        inds = [self.hr_features.index(f) for f in self.hr_exo_features]
        exo = tf.expand_dims(tf.gather(hi_res, inds, axis=-1), axis=-2)
        exo = dict(zip(self.hr_exo_features, tf.unstack(exo, axis=-1)))
        return exo

    def _combine_loss_input(self, hi_res_true, hi_res_gen):
        """Combine exogenous feature data from hi_res_true with hi_res_gen
        for loss calculation

        Parameters
        ----------
        hi_res_true : tf.Tensor
            Ground truth high resolution spatiotemporal data.
        hi_res_gen : tf.Tensor
            Superresolved high resolution spatiotemporal data generated by the
            generative model.

        Returns
        -------
        hi_res_gen : tf.Tensor
            Same as input with exogenous data combined with hi_res input
        """
        if hi_res_true.shape[-1] > hi_res_gen.shape[-1]:
            exo_dict = self.get_hr_exo_input(hi_res_true)
            exo_data = [
                tf.cast(exo_dict[feat], hi_res_gen.dtype)
                for feat in self.hr_exo_features
            ]
            hi_res_gen = tf.concat((hi_res_gen, *exo_data), axis=-1)
        return hi_res_gen

    def _un_norm_loss_input(self, x, features):
        """Restore physical units without breaking the gradient path.

        Parameters
        ----------
        x : tf.Tensor
            Normalized loss input with features on the last axis.
        features : list of str
            Feature names in tensor order.
        """
        if self._means is None or self._stdevs is None:
            msg = 'Physical losses require normalization statistics.'
            raise ValueError(msg)
        means = tf.constant([self._means[f] for f in features], dtype=x.dtype)
        stds = tf.constant([self._stdevs[f] for f in features], dtype=x.dtype)
        return x * stds + means

    def _get_loss_inputs(self, hi_res_true, hi_res_gen, loss_func):
        """Get inputs for the given loss function according to the required
        generator output features and ground truth features. If the loss
        function doesn't specify required features, this will default to using
        all output features that are not exogenous features."""

        gen_feats = getattr(loss_func, 'gen_features', 'all')
        true_feats = getattr(loss_func, 'true_features', 'all')

        if gen_feats == 'all':
            gen_feats = self.hr_out_features
        if true_feats == 'all':
            true_feats = self.hr_out_features

        if not all(f in self.hr_out_features for f in gen_feats):
            msg = (
                f'{loss_func} requires gen_features: '
                f'{loss_func.gen_features}, but these are not found in the '
                f'high-resolution output features: {self.hr_out_features}'
            )
            logger.error(msg)
            raise ValueError(msg)

        if not all(f in self.hr_features for f in true_feats):
            msg = (
                f'{loss_func} requires true_features: '
                f'{loss_func.true_features}, but these are not found '
                f'in the high-resolution features: {self.hr_features}'
            )
            logger.error(msg)
            raise ValueError(msg)

        gen_inds = [self.hr_features.index(f) for f in gen_feats]
        true_inds = [self.hr_features.index(f) for f in true_feats]

        hr_true = tf.gather(hi_res_true, true_inds, axis=-1)
        hr_gen = tf.gather(hi_res_gen, gen_inds, axis=-1)
        if getattr(loss_func, 'requires_physical_units', False):
            hr_true = self._un_norm_loss_input(hr_true, true_feats)
            hr_gen = self._un_norm_loss_input(hr_gen, gen_feats)
        return hr_true, hr_gen

    def calc_loss_gen_content(self, hi_res_true, hi_res_gen):
        """Calculate the content loss term for the generator model.

        Parameters
        ----------
        hi_res_true : tf.Tensor
            Ground truth high resolution spatiotemporal data.
        hi_res_gen : tf.Tensor
            Superresolved high resolution spatiotemporal data generated by the
            generative model.

        Returns
        -------
        loss_gen_s : tf.Tensor
            0D tensor generator model loss for the content loss comparing the
            hi res ground truth to the hi res synthetically generated output.
        loss_details : dict
            Namespace of the breakdown of loss components for the content loss
        """
        if self._loss_fun is None:
            self._loss_fun = self.get_loss_fun(self.loss_name)
        return self._loss_fun(hi_res_true, hi_res_gen)

    def get_loss_fun(self, loss):
        """Get full, possibly multi-term, loss function from the provided str
        or dictionary.

        Parameters
        ----------
        loss : str | dict
            Loss function class name from sup3r.utilities.loss_metrics
            (prioritized) or tensorflow.keras.losses or dictionary of loss
            function class names. As a dictionary this can include multiple
            loss function classes, each with dictionaries of kwargs for that
            function. Can also include a ``weight`` key providing a weight for
            each loss function. e.g.
            ``{'SpatialExtremesLoss': {'weight': 0.8},
               'MeanAbsoluteError': {'weight': 0.2}}``

        Returns
        -------
        _loss_func : Callable
            Callable loss function that takes in (hi_res_true, hi_res_gen)
            and returns a tuple of (total_loss, loss_details) where total_loss
            is a scalar tensor and loss_details is a dictionary with entries
            for each individual loss term, e.g. 'spatial_extremes_loss' and
            'mean_absolute_error' in the above example. The total_loss is a
            weighted sum of the individual loss terms according to the weights
            provided in the input dictionary.
        """
        loss = {loss: {}} if isinstance(loss, str) else copy.deepcopy(loss)
        weights = {k: v.pop('weight', 1.0) for k, v in loss.items()}
        loss_funcs = {ln: self._get_loss_fun({ln: loss[ln]}) for ln in loss}
        logger.info(
            'Using the following loss functions with weights: %s',
            weights,
        )

        def _loss_fun(hi_res_true, hi_res_gen):
            loss_details = {}
            loss = 0
            for i, (ln, loss_func) in enumerate(loss_funcs.items()):
                hr_true, hr_gen = self._get_loss_inputs(
                    hi_res_true, hi_res_gen, loss_func
                )
                val = loss_func(hr_true, hr_gen)
                loss_details[camel_to_underscore(ln)] = val
                tf.debugging.assert_all_finite(
                    val,
                    message=(
                        f'NaN or Inf values found for loss term "{ln}" with '
                        f'value {val} when running loss function {loss_func} '
                        f'generated tensor of shape {hi_res_gen.shape} and '
                        f'true tensor of shape {hi_res_true.shape}'
                    ),
                )
                loss += weights[ln] * val
            return loss, loss_details

        return _loss_fun

    @staticmethod
    def _get_loss_fun(loss):
        """Get the initialized loss function class from the sup3r loss library
        or the tensorflow losses.

        Parameters
        ----------
        loss : str | dict
            Loss function class name from sup3r.utilities.loss_metrics
            (prioritized) or tensorflow.keras.losses. Defaults to
            tf.keras.losses.MeanSquaredError. This can be provided as a dict
            with kwargs for loss functions with extra parameters.
            e.g. {'SpatialExtremesLoss': {'weight': 0.5}}

        Returns
        -------
        out : tf.keras.losses.Loss
            Initialized loss function class that is callable, e.g. if
            "MeanSquaredError" is requested, this will return
            an instance of tf.keras.losses.MeanSquaredError()
        """
        kwargs = {}
        if isinstance(loss, dict):
            loss, kwargs = next(iter(loss.items()))

        out = getattr(sup3r.utilities.loss_metrics, loss, None)
        if out is None:
            out = getattr(tf.keras.losses, loss, None)

        if out is None:
            msg = (
                'Could not find requested loss function "{}" in '
                'sup3r.utilities.loss_metrics or tf.keras.losses.'.format(loss)
            )
            logger.error(msg)
            raise KeyError(msg)

        return out(**kwargs)

    @staticmethod
    def get_optimizer_config(optimizer):
        """Get a config that defines the current model optimizer

        Parameters
        ----------
        optimizer : tf.keras.optimizers.Optimizer
            TF-Keras optimizer object (e.g., Adam)

        Returns
        -------
        config : dict
            Optimizer config
        """
        conf = optimizer.get_config()
        conf['class_name'] = optimizer.__class__.__name__
        for k, v in conf.items():
            # need to convert numpy dtypes to float/int for json.dump()
            if np.issubdtype(type(v), np.floating):
                conf[k] = float(v)
            elif np.issubdtype(type(v), np.integer):
                conf[k] = int(v)
        return conf

    @classmethod
    def get_optimizer_state(cls, optimizer):
        """Get a set of state variables for the optimizer

        Parameters
        ----------
        optimizer : tf.keras.optimizers.Optimizer
            TF-Keras optimizer object (e.g., Adam)

        Returns
        -------
        state : dict
            Optimizer state variables
        """
        lr = cls.get_optimizer_config(optimizer)['learning_rate']
        state = {'learning_rate': lr}
        for var in optimizer.variables:
            name = var.name
            var = var.numpy().flatten()
            var = np.abs(var).mean()  # collapse ndarrays into mean absolute
            state[name] = float(var)
        return state

    @staticmethod
    def update_loss_details(record, new_data, max_batches, prefix=None):
        """Update a dictionary of loss_details with loss information from a new
        batch.

        Parameters
        ----------
        record : pd.DataFrame
            Details for the last N batches, where N is the number of batches in
            an epoch, used to compute the running means.
        new_data : dict
            Namespace of the breakdown of loss components for a single new
            batch.
        max_batches : int
            Maximum number of batches to use for the running mean of loss
            details
        prefix : None | str
            Option to prefix the names of the loss data when saving to the
            loss_details dictionary. This is usually 'train_' or 'val_'

        Returns
        -------
        record : pd.DataFrame
            Same as input with details from ``new_data`` added and only the
            last ``max_batches`` rows kept.
        """
        new_index = 0 if len(record) == 0 else record.index[-1] + 1
        for k, v in new_data.items():
            # only add prefix if key doesn't already include the prefix - no
            # point in adding 'train_' to keys like 'disc_train_frac'
            key = k if prefix is None or prefix in k else prefix + k
            new_value = numpy_if_tensor(v)
            record.loc[new_index, key] = new_value
        return record.iloc[-max_batches:]

    @staticmethod
    def log_loss_details(loss_details, level='INFO'):
        """Log the loss details to the module logger.

        Parameters
        ----------
        loss_details : dict
            Namespace of the breakdown of loss components where each value is a
            running average at the current state in the epoch.
        level : str
            Log level (e.g. INFO, DEBUG)
        """
        for k, v in sorted(loss_details.items()):
            msg_format = '\t%s: %s' if isinstance(v, str) else '\t%s: %.2e'
            if level.lower() == 'info':
                logger.info(msg_format, k, v)
            else:
                logger.debug(msg_format, k, v)

    @staticmethod
    def early_stop(history, column, threshold=0.005, n_epoch=5):
        """Determine whether to stop training early based on nearly no change
        to validation loss for a certain number of consecutive epochs.

        Parameters
        ----------
        history : pd.DataFrame | None
            Model training history
        column : str
            Column from the model training history to evaluate for early
            termination.
        threshold : float
            The absolute relative fractional difference in validation loss
            between subsequent epochs below which an early termination is
            warranted. E.g. if val losses were 0.1 and 0.0998 the relative
            diff would be calculated as 0.0002 / 0.1 = 0.002 which would be
            less than the default thresold of 0.01 and would satisfy the
            condition for early termination.
        n_epoch : int
            The number of consecutive epochs that satisfy the threshold that
            warrants an early stop.

        Returns
        -------
        stop : bool
            Flag to stop training (True) or keep going (False).
        """
        stop = False

        if history is not None and len(history) > n_epoch + 1:
            diffs = np.abs(np.diff(history[column]))
            if all(diffs[-n_epoch:] < threshold):
                stop = True
                logger.info(
                    'Found early stop condition, loss values "%s" have '
                    'absolute relative differences less than threshold %s: %s',
                    column,
                    threshold,
                    diffs[-n_epoch:],
                )

        return stop

    @abstractmethod
    def save(self, out_dir):
        """Save the model with its sub-networks to a directory.

        Parameters
        ----------
        out_dir : str
            Directory to save model files. This directory will be created
            if it does not already exist.
        """

    def finish_epoch(
        self,
        epoch,
        epochs,
        t0,
        loss_details,
        checkpoint_int,
        out_dir,
        early_stop_on,
        early_stop_threshold,
        early_stop_n_epoch,
        extras=None,
    ):
        """Perform finishing checks after an epoch is done training

        Parameters
        ----------
        epoch : int
            Epoch number that is finishing
        epochs : list
            List of epochs being iterated through
        t0 : float
            Starting time of training.
        loss_details : dict
            Namespace of the breakdown of loss components
        checkpoint_int : int | None
            Epoch interval at which to save checkpoint models.
        out_dir : str
            Directory to save checkpoint models. Should have {epoch} in
            the directory name. This directory will be created if it does not
            already exist.
        early_stop_on : str | None
            If not None, this should be a column in the training history to
            evaluate for early stopping (e.g. validation_loss_gen,
            validation_loss_disc). If this value in this history decreases by
            an absolute fractional relative difference of less than 0.01 for
            more than 5 epochs in a row, the training will stop early.
        early_stop_threshold : float
            The absolute relative fractional difference in validation loss
            between subsequent epochs below which an early termination is
            warranted. E.g. if val losses were 0.1 and 0.0998 the relative
            diff would be calculated as 0.0002 / 0.1 = 0.002 which would be
            less than the default thresold of 0.01 and would satisfy the
            condition for early termination.
        early_stop_n_epoch : int
            The number of consecutive epochs that satisfy the threshold that
            warrants an early stop.
        extras : dict | None
            Extra kwargs/parameters to save in the epoch history.

        Returns
        -------
        stop : bool
            Flag to early stop training.
        """
        self.log_loss_details(loss_details, level='INFO')
        self._history.at[epoch, 'elapsed_time'] = time.time() - t0
        entry = np.vstack(list(loss_details.values())).T
        self._history.loc[epoch, list(loss_details.keys())] = entry

        last_epoch = epoch == epochs[-1]
        chp = checkpoint_int is not None and (epoch % checkpoint_int) == 0
        if last_epoch or chp:
            msg = (
                'Model output dir for checkpoint models should have '
                f'{"{epoch}"} but did not: {out_dir}'
            )
            assert '{epoch}' in out_dir, msg
            self.save(out_dir.format(epoch=epoch))

        stop = False
        if early_stop_on is not None and early_stop_on in self._history:
            stop = self.early_stop(
                self._history,
                early_stop_on,
                threshold=early_stop_threshold,
                n_epoch=early_stop_n_epoch,
            )
            if stop:
                self.save(out_dir.format(epoch=epoch))

        if extras is not None:
            entry = np.vstack([safe_cast(v) for v in extras.values()])
            self._history.loc[epoch, list(extras)] = entry.T

        return stop

    def _distribute_value(self, value, num_replicas):
        """Split a batch-like tensor and distribute one chunk per replica."""
        value = tf.convert_to_tensor(value)
        chunks = tf.split(value, num_replicas, axis=0)
        return self.strategy.experimental_distribute_values_from_function(
            lambda ctx: chunks[ctx.replica_id_in_sync_group]
        )

    def _distribute_calc_loss_kwargs(
        self, calc_loss_kwargs, batch_size, num_replicas
    ):
        """Distribute batch-shaped loss kwargs and pass through scalars."""
        distributed = {}
        for key, value in calc_loss_kwargs.items():
            if (
                isinstance(value, (np.ndarray, tf.Tensor))
                and value.shape
                and value.shape[0] == batch_size
            ):
                distributed[key] = self._distribute_value(value, num_replicas)
                continue
            distributed[key] = value
        return distributed

    def _run_mirrored_grad(
        self,
        low_res,
        hi_res_true,
        grad_fn,
        apply_fn,
        **calc_loss_kwargs,
    ):
        """Compute gradient for one mini-batch using MirroredStrategy."""

        if self.strategy is None:
            msg = (
                'Mirrored strategy execution requested but no strategy is '
                'configured on the model.'
            )
            logger.error(msg)
            raise RuntimeError(msg)

        num_replicas = self.strategy.num_replicas_in_sync
        batch_size = low_res.shape[0]
        if batch_size % num_replicas != 0:
            msg = (
                'Batch size must be divisible by the number of mirrored '
                f'replicas. Received batch_size={batch_size} and '
                f'num_replicas={num_replicas}.'
            )
            logger.error(msg)
            raise ValueError(msg)

        dist_low_res = self._distribute_value(low_res, num_replicas)
        dist_hi_res_true = self._distribute_value(hi_res_true, num_replicas)
        dist_loss_kwargs = self._distribute_calc_loss_kwargs(
            calc_loss_kwargs, batch_size, num_replicas
        )

        per_replica_grad, per_replica_details = self.strategy.run(
            grad_fn,
            args=(dist_low_res, dist_hi_res_true),
            kwargs=dist_loss_kwargs,
        )

        total_grad = tf.nest.map_structure(
            lambda grad: (
                None
                if grad is None
                else self.strategy.reduce(
                    tf.distribute.ReduceOp.MEAN, grad, axis=None
                )
            ),
            per_replica_grad,
        )
        mean_loss_details = {
            key: self.strategy.reduce(
                tf.distribute.ReduceOp.MEAN, value, axis=None
            )
            for key, value in per_replica_details.items()
        }
        with self.strategy.scope():
            apply_fn(total_grad)
        return mean_loss_details

    @tf.function(reduce_retracing=True)
    def _run_serial_grad(
        self,
        low_res,
        hi_res_true,
        grad_fn,
        apply_fn,
        **calc_loss_kwargs,
    ):
        """Compute gradient for one mini-batch of (low_res, hi_res_true) and
        update weights in serial on one device"""

        grad, loss_details = grad_fn(
            low_res,
            hi_res_true,
            device_name=self.default_device,
            **calc_loss_kwargs,
        )
        apply_fn(grad)
        return loss_details

    def run_gradient_descent(
        self,
        low_res,
        hi_res_true,
        train_gen=True,
        train_disc=False,
        multi_gpu=False,
        **calc_loss_kwargs,
    ):
        """Run gradient descent for one mini-batch of (low_res, hi_res_true)
        and update weights

        Parameters
        ----------
        low_res : np.ndarray
            Real low-resolution data in a 4D or 5D array:
            (n_observations, spatial_1, spatial_2, features)
            (n_observations, spatial_1, spatial_2, temporal, features)
        hi_res_true : np.ndarray
            Real high-resolution data in a 4D or 5D array:
            (n_observations, spatial_1, spatial_2, features)
            (n_observations, spatial_1, spatial_2, temporal, features)
        optimizer : tf.keras.optimizers.Optimizer
            Optimizer class to use to update weights. This can be different if
            you're training just the generator or one of the discriminator
            models. Defaults to the generator optimizer.
        multi_gpu : bool
            Flag to use multi-GPU distributed training. If True and a
            strategy has been configured, the mini-batch will be distributed
            across replicas and gradients will be reduced before a single
            optimizer update is applied. If True and no strategy is
            configured, this method falls back to serial execution.
        calc_loss_kwargs : dict
            Kwargs to pass to the self.calc_loss() method

        Returns
        -------
        loss_details : dict
            Namespace of the breakdown of loss components
        """
        start_time = time.time()
        grad_fn, apply_fn = self._get_train_fns(
            train_gen=train_gen, train_disc=train_disc
        )
        use_strategy = (
            multi_gpu
            and self.strategy is not None
            and self.strategy.num_replicas_in_sync >= 1
        )
        if use_strategy:
            loss_details = self._run_mirrored_grad(
                low_res,
                hi_res_true,
                grad_fn=grad_fn,
                apply_fn=apply_fn,
                **calc_loss_kwargs,
            )
            msg = (
                'Finished mirrored gradient descent step on '
                f'{self.strategy.num_replicas_in_sync} replicas in '
                f'{time.time() - start_time:.4f} seconds'
            )
        else:
            loss_details = self._run_serial_grad(
                low_res,
                hi_res_true,
                grad_fn=grad_fn,
                apply_fn=apply_fn,
                **calc_loss_kwargs,
            )
            msg = (
                'Finished single gradient descent step in '
                f'{time.time() - start_time:.4f} seconds'
            )
        logger.debug(msg)
        return loss_details

    def _reshape_norm_exo(self, hi_res, hi_res_exo, exo_name, norm_in=True):
        """Reshape the hi_res_exo data to match the hi_res tensor (if
        necessary) and normalize (if requested).

        Parameters
        ----------
        hi_res : ndarray
            Synthetically generated high-resolution data, usually a 4D or 5D
            array with shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)
        hi_res_exo : np.ndarray
            This should be a 4D array for spatial enhancement model or 5D array
            for a spatiotemporal enhancement model (obs, spatial_1, spatial_2,
            (temporal), features) corresponding to the high-resolution
            spatial_1, spatial_2, temporal. This data will be input to the
            custom phygnn Sup3rAdder or Sup3rConcat layer if found in the
            generative network. This differs from the exogenous_data input in
            that exogenous_data always matches the low-res input. For this
            function, hi_res_exo can also be a 3D array (spatial_1, spatial_2,
            1). Note that this input gets normalized if norm_in=True.
        exo_name : str
            Name of feature corresponding to hi_res_exo data.
        norm_in : bool
            Flag to normalize low_res input data if the self._means,
            self._stdevs attributes are available. The generator should always
            received normalized data with mean=0 stdev=1. This also normalizes
            hi_res_topo.

        Returns
        -------
        hi_res_topo : np.ndarray
            Same as input but reshaped to match hi_res (if necessary) and
            normalized (if requested)
        """
        if hi_res_exo is None:
            return hi_res_exo

        if norm_in and self._means is not None:
            exo_name = (
                exo_name.replace('_obs', '')
                if exo_name not in self._means
                else exo_name
            )
            hi_res_exo = (
                hi_res_exo.copy() - self._means[exo_name]
            ) / self._stdevs[exo_name]

        if len(hi_res_exo.shape) == 3:
            hi_res_exo = np.expand_dims(hi_res_exo, axis=0)
            hi_res_exo = np.repeat(hi_res_exo, hi_res.shape[0], axis=0)
        if len(hi_res_exo.shape) == 4 and len(hi_res.shape) == 5:
            hi_res_exo = np.expand_dims(hi_res_exo, axis=3)
            hi_res_exo = np.repeat(hi_res_exo, hi_res.shape[3], axis=3)

        if len(hi_res_exo.shape) != len(hi_res.shape):
            msg = (
                'hi_res and hi_res_exo arrays are not of the same rank: '
                '{} and {}'.format(hi_res.shape, hi_res_exo.shape)
            )
            logger.error(msg)
            raise RuntimeError(msg)

        return hi_res_exo

    def run_exo_layer(self, layer, input_array, exogenous_data, norm_in=True):
        """run_exo_layer method used in public ``generate`` method. Runs a
        layer that combines exogenous data with the hi_res data. These layers
        can include single or multiple exogenous features and also single or
        multiple gridded exogenous features (in the case when the former
        is exogenous observation features).

        Parameters
        ----------
        layer : tf.keras.layers.Layer
            Layer to run on the hi_res data. This should be a custom layer
            that combines exogenous data with the hi_res data.
        input_array : np.ndarray
            Either high or low-resolution input data, usually a 4D or 5D array
            of shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)
        exogenous_data : dict | ExoData
            Special dictionary (class:`ExoData`) of exogenous feature data with
            entries describing whether features should be combined at input, a
            mid network layer, or with output. This doesn't have to include the
            'model' key since this data is for a single step model.
        norm_in : bool
            Flag to normalize low_res input data if the self._means,
            self._stdevs attributes are available. The generator should always
            received normalized data with mean=0 stdev=1. This also normalizes
            exogenous data.
        """
        feat_stack = []
        extras = []
        features = getattr(layer, 'features', [layer.name])
        exo_features = getattr(layer, 'exo_features', [])
        for feat in features + exo_features:
            missing_feat = feat not in exogenous_data
            if missing_feat and '_obs' in feat:
                msg = (
                    f'{feat} does not match any features in exogenous_data '
                    f'({list(exogenous_data)}). Will try to run without this '
                    'feature.'
                )
                logger.warning(msg)
                continue
            if missing_feat:
                msg = (
                    f'{feat} does not match any features in exogenous_data '
                    f'({list(exogenous_data)}). This feature is required for '
                    f'layer {layer.name}.'
                )
                logger.error(msg)
                raise KeyError(msg)
            exo = exogenous_data.get_combine_type_data(feat, 'layer')
            exo = self._reshape_norm_exo(
                input_array,
                exo,
                feat,
                norm_in=norm_in,
            )
            if feat in features:
                feat_stack.append(exo)
            else:
                extras.append(exo)
        hr_exo = (
            np.concatenate(feat_stack, axis=-1)
            if len(feat_stack) > 0
            else None
        )
        if len(extras) > 0:
            extras = np.concatenate(extras, axis=-1)
            return layer(input_array, hr_exo, extras, training=False)
        return layer(input_array, hr_exo, training=False)

    def generate(
        self, low_res, norm_in=True, un_norm_out=True, exogenous_data=None
    ):
        """Use the generator model to generate high res data from low res
        input. This is the public generate function.

        Parameters
        ----------
        low_res : np.ndarray
            Low-resolution input data, usually a 4D or 5D array of shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)
        norm_in : bool
            Flag to normalize low_res input data if the self._means,
            self._stdevs attributes are available. The generator should always
            received normalized data with mean=0 stdev=1. This also normalizes
            exogenous data.
        un_norm_out : bool
           Flag to un-normalize synthetically generated output data to physical
           units
        exogenous_data : dict | ExoData | None
            Special dictionary (class:`ExoData`) of exogenous feature data with
            entries describing whether features should be combined at input, a
            mid network layer, or with output. This doesn't have to include
            the 'model' key since this data is for a single step model.

        Returns
        -------
        hi_res : ndarray
            Synthetically generated high-resolution data, usually a 4D or 5D
            array with shape:
            (n_obs, spatial_1, spatial_2, n_features)
            (n_obs, spatial_1, spatial_2, n_temporal, n_features)
        """
        if (
            not isinstance(exogenous_data, ExoData)
            and exogenous_data is not None
        ):
            exogenous_data = ExoData(exogenous_data)

        low_res = self._combine_fwp_input(low_res, exogenous_data)
        if norm_in and self._means is not None:
            low_res = self.norm_input(low_res)

        hi_res = self.generator.layers[0](low_res, training=False)
        layer_num = 1
        try:
            for i, layer in enumerate(self.generator.layers[1:]):
                layer_num = i + 1
                hi_res = (
                    self.run_exo_layer(
                        layer, hi_res, exogenous_data, norm_in=norm_in
                    )
                    if isinstance(layer, SUP3R_LAYERS)
                    else layer(hi_res, training=False)
                )
        except Exception as e:
            msg = 'Could not run layer #{} "{}" on tensor of shape {}'.format(
                layer_num, layer, hi_res.shape
            )
            logger.error(msg)
            raise RuntimeError(msg) from e

        hi_res = hi_res.numpy()

        if un_norm_out and self._means is not None:
            hi_res = self.un_norm_output(hi_res)

        return self._combine_fwp_output(hi_res, exogenous_data)

    @classmethod
    def _run_exo_layer(cls, layer, input_array, hi_res_exo):
        """Private run_exo_layer method used in ``_tf_generate``. Runs a layer
        that combines exogenous data with the hi_res data. These layers can
        include single or multiple exogenous features."""
        msg = (
            '{} does not match any features in exogenous_data '
            f'({list(hi_res_exo)})'
        )
        features = getattr(layer, 'features', [layer.name])
        exo_features = getattr(layer, 'exo_features', [])
        feat_stack = []
        extras = []
        for feat in features + exo_features:
            assert feat in hi_res_exo, msg.format(feat)
            if feat in features:
                feat_stack.append(tf.cast(hi_res_exo[feat], input_array.dtype))
            else:
                extras.append(tf.cast(hi_res_exo[feat], input_array.dtype))
        hr_exo = tf.concat(feat_stack, axis=-1)
        if len(extras) > 0:
            extras = tf.concat(extras, axis=-1)
            return layer(input_array, hr_exo, extras)
        return layer(input_array, hr_exo)

    @tf.function
    def _tf_generate(self, low_res, hi_res_exo=None):
        """Use the generator model to generate high res data from low res input

        Parameters
        ----------
        low_res : np.ndarray
            Real low-resolution data. The generator should always
            received normalized data with mean=0 stdev=1.
        hi_res_exo : dict
            Dictionary of exogenous_data with same resolution as hi_res data
            e.g. ``{'topography': np.array}``
            The arrays in this dictionary should be a 4D array for spatial
            enhancement model or 5D array for a spatiotemporal enhancement
            model ``(obs, spatial_1, spatial_2, (temporal), features)``
            corresponding to the high-resolution spatial_1 and spatial_2. This
            data will be input to the custom phygnn Sup3rAdder or Sup3rConcat
            layer if found in the generative network. This differs from the
            exogenous_data input in that exogenous_data always matches the
            low-res input.

        Returns
        -------
        hi_res : tf.Tensor
            Synthetically generated high-resolution data
        """
        hi_res = self.generator.layers[0](low_res)
        layer_num = 1
        for i, layer in enumerate(self.generator.layers[1:]):
            try:
                layer_num = i + 1
                if isinstance(layer, SUP3R_LAYERS):
                    hi_res = self._run_exo_layer(layer, hi_res, hi_res_exo)
                else:
                    hi_res = layer(hi_res)
            except Exception as e:
                msg = (
                    f'Could not run layer #{layer_num} "{layer}" on tensor '
                    f'of shape {hi_res.shape}'
                )
                logger.error(msg)
                raise RuntimeError(msg) from e

        return hi_res

    def _get_train_fns(self, train_gen=True, train_disc=False):
        """Get fixed-mode grad/apply functions for the current train step."""
        if train_gen and not train_disc:
            return self.get_single_grad_gen, self.apply_grad_gen
        if train_disc and not train_gen:
            return self.get_single_grad_disc, self.apply_grad_disc

        msg = (
            'train_gen and train_disc flags cannot both be True or both '
            'be False. Received train_gen={} and train_disc={}'.format(
                train_gen, train_disc
            )
        )
        logger.error(msg)
        raise ValueError(msg)

    def _mask_obs_in_exo(self, hi_res_exo, spatial_mask=True):
        """Mask temporal slices and random obs values in the exo dict.

        For each key in ``self.obs_features``, values in
        ``self._temporal_mask_range`` and ``self._spatial_mask_fraction`` of
        the spatial locations are replaced with NaN. Spatial mask decisions
        are broadcast across all non-spatial dimensions. All other keys are
        returned unchanged. This is called inside ``get_single_grad_gen`` so
        that the generator receives sparser observations than the loss.

        Parameters
        ----------
        hi_res_exo : dict
            Exogenous high-resolution input dict returned by
            ``get_hr_exo_input``.
        spatial_mask : bool
            Whether to apply random masking using ``spatial_mask_fraction``.
            Temporal range masking is always applied.

        Returns
        -------
        dict
            Copy of ``hi_res_exo`` with obs features partially masked.
        """
        out = dict(hi_res_exo)
        for k in self.obs_features:
            v = out[k]
            if self._temporal_mask_range is not None:
                start, stop = self._temporal_mask_range
                time = tf.range(tf.shape(v)[-2])
                time_mask = tf.math.logical_and(time >= start, time < stop)
                time_mask = tf.reshape(time_mask, (1, 1, 1, -1, 1))
                nan_fill = tf.fill(
                    tf.shape(v), tf.cast(float('nan'), v.dtype)
                )
                v = tf.where(time_mask, nan_fill, v)
            if spatial_mask:
                mask_shape = tf.concat(
                    (
                        tf.shape(v)[:3],
                        tf.ones(tf.rank(v) - 3, dtype=tf.int32),
                    ),
                    axis=0,
                )
                drop = tf.random.uniform(mask_shape, dtype=v.dtype)
                drop = drop < self._spatial_mask_fraction
                nan_fill = tf.fill(
                    tf.shape(v), tf.cast(float('nan'), v.dtype)
                )
                v = tf.where(drop, nan_fill, v)
            out[k] = v
        return out

    @tf.function(reduce_retracing=True)
    def get_single_grad_gen(
        self,
        low_res,
        hi_res_true,
        device_name=None,
        **calc_loss_kwargs,
    ):
        """Run generator-only gradient calculation for one mini-batch."""
        with self._training_scope(device_name), tf.GradientTape() as tape:
            hi_res_exo = self.get_hr_exo_input(hi_res_true)
            hi_res_exo = self._mask_obs_in_exo(hi_res_exo)
            hi_res_gen = self._tf_generate(low_res, hi_res_exo)
            loss, loss_details = self.calc_loss(
                hi_res_true, hi_res_gen, **calc_loss_kwargs
            )
            grad = tape.gradient(loss, self.generator_weights)
        return grad, loss_details

    @tf.function(reduce_retracing=True)
    def apply_grad_gen(self, grad):
        """Apply a generator gradient update."""
        self.optimizer.apply_gradients(zip(grad, self.generator_weights))

    @tf.function(reduce_retracing=True)
    def get_single_grad_disc(
        self,
        low_res,
        hi_res_true,
        device_name=None,
        **calc_loss_kwargs,
    ):
        """Run discriminator-only gradient calculation for one mini-batch."""
        raise NotImplementedError(
            'This model does not have a discriminator, so '
            'get_single_grad_disc is not implemented.'
        )

    @tf.function
    def apply_grad_disc(self, grad):
        """Apply a discriminator gradient update."""
        raise NotImplementedError(
            'This model does not have a discriminator, so '
            'apply_grad_disc is not implemented.'
        )

    @abstractmethod
    def calc_loss(
        self,
        hi_res_true,
        hi_res_gen,
        weight_gen_advers=0.001,
        train_gen=True,
        train_disc=False,
        compute_disc=False,
    ):
        """Calculate the GAN loss function using generated and true high
        resolution data."""
