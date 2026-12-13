Trainers
========

.. currentmodule:: tianshou.trainer

Import from ``tianshou.trainer``. Each ``run`` returns a fresh
:class:`TrainStats`. Evaluation is a separate call to a
:class:`~tianshou.data.Collector`.

Online training
---------------

.. autoclass:: OffpolicyTrainer
   :members: run

.. autoclass:: OnpolicyTrainer
   :members: run

Fixed datasets
--------------

.. autoclass:: OfflineTrainer
   :members: run

Run statistics
--------------

.. autoclass:: TrainStats()
