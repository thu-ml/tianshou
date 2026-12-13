Networks and heads
==================

.. currentmodule:: tianshou.utils.net

Import the networks and heads from ``tianshou.utils.net``. See
:doc:`how to write a recurrent network <../tutorials/networks>` and the
:ref:`expected shapes of each model's outputs <spec/en/README:4. Networks, actions and memory>`.

Single-step networks
--------------------

.. autoclass:: tianshou.utils.net.common.MLP
   :members: forward

.. autoclass:: Atari
   :members: encoder, forward

Discrete action heads
---------------------

.. autoclass:: Dueling
   :members: forward

.. autoclass:: NoisyLinear
   :members: forward

.. autoclass:: QuantileHead
   :members: forward

Curiosity
---------

.. autoclass:: IntrinsicCuriosityModule
   :members: forward

Tensor helpers
--------------

These functions live in ``tianshou.utils.net.common``.

.. autofunction:: tianshou.utils.net.common.features

.. autofunction:: tianshou.utils.net.common.with_action

.. autofunction:: tianshou.utils.net.common.optimize
