Policy gradients
================

.. currentmodule:: tianshou.policy

Import these classes and ``gae`` from ``tianshou.policy``. Use an
:class:`~tianshou.trainer.OnpolicyTrainer` to collect a fresh rollout
for each call to ``learn``. See the :doc:`continuous PPO tutorial <../tutorials/continuous>`
and the :ref:`objectives and sources <spec/references:Policy gradients · 策略梯度>`.

Advantages and baselines
------------------------

.. autofunction:: gae

.. autoclass:: PGPolicy
   :members: learn, compute_returns, loss, value_loss

.. autoclass:: A2CPolicy

   For all constructor options, see :class:`PGPolicy`.

Clipped policy updates
----------------------

.. autoclass:: PPOPolicy
   :members: loss, value_loss

Natural gradients
-----------------

.. autoclass:: NPGPolicy

.. autoclass:: TRPOPolicy

Adversarial imitation
---------------------

See the :ref:`GAIL reward and update order <spec/references:Imitation and offline learning · 模仿与离线学习>`.

.. autoclass:: GAILPolicy
