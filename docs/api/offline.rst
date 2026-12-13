Imitation and offline RL
========================

.. currentmodule:: tianshou.policy

Import these classes from ``tianshou.policy``. An
:class:`~tianshou.trainer.OfflineTrainer` draws samples from a fixed
dataset. For imitation from fresh rollouts, see :class:`GAILPolicy`.
Start with the :doc:`offline tutorial <../tutorials/offline>` or compare
the :ref:`losses and their sources <spec/references:Imitation and offline learning · 模仿与离线学习>`.

Behavior cloning
----------------

.. autoclass:: ImitationPolicy
   :members: learn

Continuous actions
------------------

.. autoclass:: TD3BCPolicy

.. autoclass:: BCQPolicy

.. autoclass:: CQLPolicy

Discrete actions
----------------

.. autoclass:: DiscreteBCQPolicy

.. autoclass:: DiscreteCQLPolicy

.. autoclass:: DiscreteCRRPolicy
