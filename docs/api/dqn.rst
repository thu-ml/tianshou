Discrete Q-learning
===================

.. currentmodule:: tianshou.policy

All classes here are available in ``tianshou.policy``. They use
:class:`~tianshou.policy.returns.NStepPolicy` to construct targets and return priorities.
Start with :doc:`DQN on CartPole <../tutorials/cartpole>` or compare
the :ref:`objectives and sources <spec/references:Discrete Q · 离散 Q 学习>`.

Double DQN is an option on the policy. Dueling is a
:class:`network head <tianshou.utils.net.Dueling>`. The
:download:`Rainbow example <../../examples/discrete.py>` combines
them with C51, noisy layers, multi-step targets and prioritized replay.

Scalar and branching Q-values
-----------------------------

.. autoclass:: DQNPolicy
   :members: set_eps, objective, td_loss

.. autoclass:: BranchingDQNPolicy

Categorical returns
-------------------

.. autoclass:: C51Policy

Quantile regression
-------------------

.. autoclass:: QRDQNPolicy

.. autoclass:: IQNPolicy

.. autoclass:: FQFPolicy
